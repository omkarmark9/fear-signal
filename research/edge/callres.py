"""Resolution and scores of the SMH call rows (Amendment A10; research/edge/smhcall.py).

The event every column of a call row forecasts (rows from engine edge-live-1.4 on, whose detail carries
smhcall.EVENT_A10), for the row's contract, limit, entry (the ask at the origin) and sell-by session:
  target  on some session s, origin < s <= sell-by, the contract trades at or above the limit: its daily session
          high in the archived per-contract OHLC is >= limit; filled at that session's open if the contract opened
          at or above the limit, else at the limit;
  time    no such session: sold at the archived closing bid on the sell-by date, floored at 0.
Realized return R = proceeds / entry - 1.
A row is decided only from a complete record, whatever its outcome: every session in (origin, sell-by] needs its
daily OHLC record (a traded bar, or an explicit no-trade row: volume 0, so no trade at or above the limit), and the
sell-by session its closing quote. A closing quote does not decide a session: a bid is not a trade, and a bid below
the limit cannot rule out a trade at or above it that day. The full record is required of every row, a target hit
early included, because a target needs records only up to its hit while a time exit needs all of them: scoring rows
as soon as they can be decided would over-represent targets (before the sell-by, only targets can be decided), which
favours the column with the highest target odds. This is the outcome selection that A10 (a) removed from section 10.
Until the record is complete the row is pending (a hit already seen is shown in hit_seen, unscored); once the
scorer's date passes the sell-by (the sell-by evening's snapshot is the last one that archives the contract) an
incomplete row is void, with the sessions that lack a record.
What the columns price (smhcall.py): P, Q and the owner's B0 price a proxy of this event, the contract's MARK
reaching the limit (at the underlying's open and session high; B0 on its sub-steps). A trade at the limit can print at
the ask while the mark is about half a spread lower, so the resolved target is expected to occur at least as often as
every column prices it; in the log score that favours the column with the highest target odds (P). PREREG_P.md A10
(f) states the size; the call rows never enter section 10.
Rows logged before A10 forecast another event (the BID reaching the limit, which no archive records): they are
returned as void_pre_A10 and never resolved.

Archives (snapshot.py; one directory per session evening, data/raw/edge/chains/<YYYY-MM-DD>_close/, record
snapshots only, tagged development snapshots ignored):
  _call_quotes.json   the logged contracts' closing quotes on that session (bid, ask, last, mark); used only when it
                      was taken on that session after 16:15 (the sell-by bid of a time exit)
  _call_ohlc.parquet  their daily OHLC as Yahoo served it that evening (sessions on or before it); a bar dated on
                      the archive's own session counts only when fetched that evening after 16:15 (else it may be
                      partial)
A session's record is a traded bar (a finite high and a volume that is not 0) if any archive has one, else an explicit
no-trade row (volume 0); among records of the same kind the first in the order of the archives' dates (the record
closest to the session) wins. A row with neither a finite high nor a volume is no record. Archives dated after asof
are ignored, so a resolution is reproducible as of a date.

Scores per column (model = P (B1), market = Q, owner = B0, other = the B1S challenger): the categorical log score over
{target, time} (probabilities floored at 1e-4 and renormalised, as scoreedge's), the two-outcome Brier score, the
squared error of e_ret against R and, informational, the pinball loss of ret_q05/q50/q95 against R. Kelly rows are
not scored. No call row enters section 10 or sizes anything.

  python -m research.edge.callres [--runs DIR] [--archive DIR] [--asof YYYY-MM-DD]     prints; writes nothing
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data" / "raw" / "edge" / "chains"
RUNS = ROOT / "outputs" / "edge" / "runs"
FLOOR = 1e-4                 # as research/edge/scoreedge.py
A10_ENGINE = (1, 4)          # the first engine (edge-live-1.4) whose call rows forecast the traded-high event
COLS = ("model", "market", "owner", "other")
QUANTILES = (("ret_q05", 0.05), ("ret_q50", 0.50), ("ret_q95", 0.95))
SNAP_DIR = re.compile(r"^(\d{4}-\d{2}-\d{2})_close$")
RECORD_RUN_FILE = re.compile(r"^\d{4}-\d{2}-\d{2}_(am|pm)\.csv$")
QUOTES_FILE, OHLC_FILE = "_call_quotes.json", "_call_ohlc.parquet"


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def engine_version(model_version) -> tuple | None:
    m = re.match(r"edge-live-(\d+)\.(\d+)", str(model_version or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def is_a10_row(model_version, detail) -> bool:
    """A call row forecasts the A10 event when its engine is edge-live-1.4 or later and its detail names the event."""
    from .smhcall import EVENT_A10
    v = engine_version(model_version)
    return v is not None and v >= A10_ENGINE and EVENT_A10 in str(detail or "")


def _after_close(stamp, day: pd.Timestamp) -> bool:
    """True when the time stamp (New York) is on the session's evening, at or after 16:15."""
    try:
        t = pd.Timestamp(stamp)
    except (TypeError, ValueError):
        return False
    return (not pd.isna(t)) and t.normalize() == day and t >= day + pd.Timedelta(hours=16, minutes=15)


def load_archives(archive_dir: Path, asof: pd.Timestamp | None = None) -> tuple[dict, dict]:
    """(quotes, ohlc) from every record snapshot under archive_dir dated on or before asof:
    quotes[(contract, session)] = that session's closing quote, from the session's own snapshot taken that evening
    (at or after 16:15);
    ohlc[(contract, session)] = the session's daily record: a traded bar {traded: True, open, high, low, close, volume,
    archive} (a finite high and a volume that is not 0; an unknown volume counts as traded) or an explicit no-trade
    row {traded: False, volume: 0, archive} (Yahoo listed the session with volume 0: no trade, so no trade at or above
    any limit). A traded bar in any archive outranks a no-trade row; among records of the same kind the first in the
    order of the archives' dates wins. A row dated on its archive's own session counts only when the history was
    fetched that evening at or after 16:15 (else the bar may be partial); a row with neither a finite high nor a
    volume is no record."""
    quotes, ohlc = {}, {}
    root = Path(archive_dir)
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and SNAP_DIR.match(d.name)),
                  key=lambda d: d.name) if root.exists() else []
    nan = float("nan")
    for d in dirs:
        day = pd.Timestamp(SNAP_DIR.match(d.name).group(1))
        if asof is not None and day > asof:
            continue
        qf = d / QUOTES_FILE
        j = {}
        if qf.exists():
            try:
                j = json.load(open(qf))
            except Exception:
                j = {}
            if j.get("t0") == f"{day:%Y-%m-%d}" and _after_close(j.get("started_ny"), day):
                for sym, q in (j.get("contracts") or {}).items():
                    quotes[(sym, day)] = q
        of = d / OHLC_FILE
        if not of.exists():
            continue
        try:
            o = pd.read_parquet(of)
        except Exception:
            continue
        for r in o.to_dict("records"):
            s = pd.Timestamp(r.get("date")).normalize()
            if s > day:
                continue
            if s == day and not _after_close(r.get("fetched_ny", j.get("fetched_ny")), day):
                continue
            hi, vol = _num(r.get("high")), _num(r.get("volume"))
            if np.isfinite(vol) and vol <= 0:
                rec = {"traded": False, "open": nan, "high": nan, "low": nan, "close": nan, "volume": 0.0,
                       "archive": d.name}
            elif np.isfinite(hi):
                rec = {"traded": True, "open": _num(r.get("open")), "high": hi, "low": _num(r.get("low")),
                       "close": _num(r.get("close")), "volume": vol, "archive": d.name}
            else:
                continue
            k = (r.get("contract"), s)
            cur = ohlc.get(k)
            if cur is None or (rec["traded"] and not cur["traded"]):
                ohlc[k] = rec
    return quotes, ohlc


def _valid_bid(q: dict | None) -> float:
    """The closing bid of a usable closing quote (a quote with an ask; a bid of 0 is a real bid), else NaN."""
    if not q or q.get("status", "ok") != "ok":
        return np.nan
    bid, ask = _num(q.get("bid")), _num(q.get("ask"))
    return bid if (np.isfinite(bid) and bid >= 0 and np.isfinite(ask) and ask > 0) else np.nan


def outcome(contract: str, limit: float, entry: float, sessions: pd.DatetimeIndex, sell_by: pd.Timestamp,
            quotes: dict, ohlc: dict, asof: pd.Timestamp) -> dict:
    """The A10 event for one contract over its sessions (origin < s <= sell-by), decided only from a complete record:
    every session's daily OHLC record (a traded bar or an explicit no-trade row) and the sell-by session's closing
    quote, whatever the outcome (module docstring). Before that: pending (hit_seen shows a hit already in the
    record, unscored); once asof is past the sell-by: void if the record is still incomplete."""
    res = {"status": "pending", "outcome_session": None, "fill_source": None, "proceeds": np.nan,
           "realized_return": np.nan, "missing_sessions": "", "hit_seen": "", "reason": ""}
    if not len(sessions) or sessions[-1] != sell_by:
        return dict(res, status="void", reason="the session list does not end at the sell-by")
    final = asof > sell_by           # the sell-by evening's snapshot is the last one that archives the contract
    missing, hit = [], None
    for s in sessions:
        if s > asof:
            break
        o = ohlc.get((contract, s))
        if o is None:
            missing.append(s)
        elif hit is None and o["traded"] and o["high"] >= limit:
            hit = (s, o)
    bid = _valid_bid(quotes.get((contract, sell_by))) if sell_by <= asof else np.nan
    res["missing_sessions"] = ";".join(f"{x:%Y-%m-%d}" for x in missing)
    if hit is not None:
        res["hit_seen"] = f"{hit[0]:%Y-%m-%d}"
    if missing or not np.isfinite(bid):
        why = ([f"no OHLC record for {res['missing_sessions']}"] if missing else []) + \
              ([f"no closing bid on the sell-by {sell_by:%Y-%m-%d}"] if sell_by <= asof and not np.isfinite(bid) else [])
        if final:
            return dict(res, status="void", reason="incomplete record: " + "; ".join(why))
        res["reason"] = (f"scored once the record is complete through the sell-by {sell_by:%Y-%m-%d}"
                         + ("; so far " + "; ".join(why) if why else "")
                         + (f"; a hit was seen on {res['hit_seen']} (not scored until then)" if hit is not None else ""))
        return res
    if hit is not None:
        s, o = hit
        fill = o["open"] if (np.isfinite(o["open"]) and o["open"] >= limit) else limit
        return dict(res, status="target", outcome_session=s, fill_source="ohlc", proceeds=fill,
                    realized_return=fill / entry - 1.0)
    v = max(bid, 0.0)
    return dict(res, status="time", outcome_session=sell_by, fill_source="sell_by_bid", proceeds=v,
                realized_return=v / entry - 1.0)


def cat2(p_target: float, p_time: float, y: int) -> tuple[float, float]:
    """(log score, Brier) over {target (y = 0), time (y = 1)}; probabilities floored at FLOOR and renormalised."""
    p = np.array([p_target, p_time], float)
    if not np.all(np.isfinite(p)) or p.sum() <= 0:
        return np.nan, np.nan
    q = np.clip(p, FLOOR, 1.0)
    q = q / q.sum()
    return float(math.log(q[y])), float(np.sum((p / p.sum() - np.eye(2)[y]) ** 2))


def pinball(y: float, v: float, q: float) -> float:
    """Pinball (quantile) loss of the q-quantile forecast v for the outcome y: (q - 1{y < v}) (y - v)."""
    if not (np.isfinite(y) and np.isfinite(v)):
        return np.nan
    return float((q - (1.0 if y < v else 0.0)) * (y - v))


def parse_detail(key: str, detail: str, exit_day) -> dict:
    """Contract, limit, entry, expiry and sell-by of a call row (snapshot.parse_call_row)."""
    from .snapshot import parse_call_row
    return parse_call_row(key, detail, exit_day) or {}


def _sessions(origin: pd.Timestamp, sell_by: pd.Timestamp, sessions: pd.DatetimeIndex | None) -> pd.DatetimeIndex:
    if sessions is not None:
        s = pd.DatetimeIndex(sessions).normalize()
        return s[(s > origin) & (s <= sell_by)]
    from . import livedata
    return pd.DatetimeIndex(livedata._livecal().sessions_between(origin + pd.Timedelta(days=1), sell_by))


def resolve_call_rows(rows: pd.DataFrame, archive_dir: Path | str = ARCHIVE, asof: pd.Timestamp | None = None,
                      sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """One row per logged call forecast (run, key): its status (target, time, void, void_pre_A10, pending), the fill
    and the realized return, and per column (model, market, owner, other) the log score and Brier over {target,
    time} and the squared error of e_ret. rows: call rows of one or more run files (section 'call'). asof: the last
    date whose evening archive may exist (default: today in New York). sessions: the session calendar (default: the
    live calendar)."""
    if asof is None:
        asof = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    asof = pd.Timestamp(asof).normalize()
    rows = rows[rows["section"].astype(str) == "call"] if "section" in rows else rows
    quotes, ohlc = load_archives(Path(archive_dir), asof)
    out = []
    for (run, key), g in rows.groupby(["run", "key"], sort=True):
        ev = g.set_index("event")
        first = g.iloc[0]
        rec = {"run": run, "origin": str(first.get("origin", "")), "key": key,
               "model_version": first.get("model_version", ""), "other_name": first.get("other_name", "")}
        c = parse_detail(key, first.get("detail", ""), first.get("exit_day", ""))
        rec.update(contract=c.get("contract"), limit=c.get("limit", np.nan), entry=c.get("entry", np.nan),
                   sell_by=f"{c['sell_by']:%Y-%m-%d}" if c.get("sell_by") is not None else "")
        if not is_a10_row(first.get("model_version"), first.get("detail")):
            out.append(dict(rec, status="void_pre_A10",
                            reason="logged before Amendment A10: its event (the bid reaching the limit) is not observable"))
            continue
        ok = bool(c) and np.isfinite(rec["limit"]) and np.isfinite(rec["entry"]) and rec["entry"] > 0
        if not ok or c.get("sell_by") is None:
            out.append(dict(rec, status="void", reason="the row's detail lacks the contract, limit, entry or sell-by"))
            continue
        origin = pd.Timestamp(str(first.get("origin"))).normalize()
        ss = _sessions(origin, c["sell_by"], sessions)
        r = outcome(c["contract"], rec["limit"], rec["entry"], ss, c["sell_by"], quotes, ohlc, asof)
        rec.update(r)
        if r["outcome_session"] is not None:
            rec["outcome_session"] = f"{r['outcome_session']:%Y-%m-%d}"
        if r["status"] in ("target", "time"):
            y = 0 if r["status"] == "target" else 1
            for col in COLS:
                pt = _num(ev[col].get("target")) if "target" in ev.index and col in ev else np.nan
                pm = _num(ev[col].get("time")) if "time" in ev.index and col in ev else np.nan
                rec[f"ls_{col}"], rec[f"br_{col}"] = cat2(pt, pm, y)
                er = _num(ev[col].get("e_ret")) if "e_ret" in ev.index and col in ev else np.nan
                rec[f"se_{col}"] = (er - r["realized_return"]) ** 2 if np.isfinite(er) else np.nan
                for evq, q in QUANTILES:
                    v = _num(ev[col].get(evq)) if evq in ev.index and col in ev else np.nan
                    rec[f"pl_{col}_{evq[-3:]}"] = pinball(r["realized_return"], v, q)
        out.append(rec)
    return pd.DataFrame(out)


def record_call_rows(runs_dir: Path = RUNS) -> pd.DataFrame:
    """The call rows of the record's run files (<origin>_<am|pm>.csv; tagged development runs excluded)."""
    frames = []
    for fn in sorted(Path(runs_dir).glob("*.csv")):
        if not RECORD_RUN_FILE.match(fn.name):
            continue
        d = pd.read_csv(fn, dtype={"detail": str, "exit_day": str, "model_version": str, "other_name": str},
                        low_memory=False)
        if "section" in d:
            frames.append(d[d["section"] == "call"])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["run", "key", "section", "event"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--archive", default=str(ARCHIVE))
    ap.add_argument("--asof", default=None)
    a = ap.parse_args(argv)
    res = resolve_call_rows(record_call_rows(Path(a.runs)), Path(a.archive),
                            pd.Timestamp(a.asof) if a.asof else None)
    if res.empty:
        print("no call rows")
        return 0
    cols = [c for c in ("run", "key", "status", "outcome_session", "fill_source", "realized_return", "ls_model",
                        "ls_market", "ls_owner", "ls_other", "reason") if c in res]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 90):
        print(res[cols].to_string(index=False))
    print(json.dumps(res["status"].value_counts().to_dict()))
    return 0


if __name__ == "__main__":
    main()
