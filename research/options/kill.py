"""KT1, the options kill test: does model 1's sigma-tilde pick cheap straddles within a month?

Everything the test uses is fixed in research/options/KILL_TEST.md, which was committed
before any option price for it was collected. This module:
- reproduces the declared sample of 30 names (``select_names``) and the task list (``build_tasks``);
- copies the Robinhood option calls made by the collection agents out of their transcripts into
  one raw file (``extract``), so no price is ever retyped by hand;
- applies the declared strike rule to those raw calls (``build_records``);
- turns records into pairs and applies the exclusions (``pairs``);
- runs the primary test and the reported secondaries (``analyse``), once (``main``).

It imports src/fearsignal read-only (hvol, options, protocol) and changes nothing there.
Vendor prices stay in data/raw/options_kill (never committed); outputs/options holds derived
quantities only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fearsignal import universe  # noqa: E402
from fearsignal.trading import hvol, options, protocol  # noqa: E402

HERE = ROOT / "research" / "options"
RAW = protocol.RAW / "options_kill"
OUT = ROOT / "outputs" / "options"
TASKS = RAW / "tasks.json"
CALLS = RAW / "calls.jsonl"               # every collection call, input and result, copied from transcripts
ACTIONS = RAW / "corp_actions_yahoo.json"  # split and dividend history used by the name filter
QUOTES = RAW / "cost_quotes.jsonl"         # the cost snapshot's quote calls, copied from the transcript
SNAP_TASKS = RAW / "snapshot_tasks.json"   # the cost snapshot's last closes and strike candidates
LOCK_FILES = (TASKS, CALLS, ACTIONS, QUOTES, SNAP_TASKS)
TASKS_SHA256 = "0ce499ec47970c6f62f5de98cb6025a38f24286d8bf0415e3ea313f95da0e5f7"    # KILL_TEST.md
ACTIONS_SHA256 = "8eaf9167e1c6631323fd9fe0fb44e5316fb76ff1b32b6ccf95cb0fdf8e59c0d8"  # KILL_TEST.md
KAPPA20_DECLARED = 0.9516                                                             # KILL_TEST.md
# inputs outside the lock that set x, the earnings mask and S_T
CALENDAR = protocol.RAW / "earnings_calendar.json"   # "the v2 calendar, fetched 2026-11-28" (KILL_TEST.md)
CALENDAR_SHA256 = "8b1991bb6880f4ba5630c987f6f77b077d28d515b92e8211094cf4251711efae"   # config/trading_v2_inputs.json
KAPPA_FILE = protocol.OUT / "sizing_calibration.json"  # kappa_20 = 0.9516, the dev calibration H_VOL declared
KAPPA_FILE_SHA256 = "ae4b3d835702668f730747819ffb766d9347affe46e154aa5f06265e94ed771b"  # config/trading_prospective.json
SAVED = re.compile(r"Output has been saved to (\S+?\.txt)")   # the harness's notice for a result too large to show
LOCK = HERE / "inputs_lock.json"
RUNLOG = OUT / "KILL_RUNLOG.md"
RESULT = OUT / "kill_result.json"

# ------------------------------------------------------------------------------- declared constants

NAMES = ("TSLA", "AAPL", "AMZN", "META", "GOOGL", "ADBE", "APP", "ASML", "CSCO", "MRVL",
         "INTU", "IBM", "SNOW", "DELL", "VRT", "VST", "ETN", "CEG", "SNPS", "DDOG",
         "WDAY", "CDNS", "MPWR", "MDB", "EQIX", "ZS", "NET", "BIDU", "PWR", "STX")
N_NAMES = 30
LIQ_FROM, LIQ_TO = "2024-01-01", "2025-12-31"     # median daily dollar volume window (dev only)
FIRST_SESSION_BY = "2023-06-30"                   # sigma-tilde's 126-session scale exists by the first signal day
TRADES_THROUGH = "2026-11-20"                     # the last expiry in the sample
ACTIONS_FROM, ACTIONS_TO = "2023-12-01", "2026-11-30"
SPECIAL_DIV_MULT, SPECIAL_DIV_YIELD = 3.0, 0.02   # a dividend > 3x the name's median or > 2% of price is special

FIRST_MONTH, LAST_MONTH = hvol.FIRST_MONTH, hvol.LAST_MONTH   # 2024-02 .. 2026-11
RATE = hvol.RATE                                  # 4%, as H_VOL
TICK = hvol.TICK                                  # a close at or below 0.01 is a placeholder
GRIDS_ROUND = (0.5, 1.0, 2.5, 5.0, 10.0)          # H_VOL's candidates
GRIDS_SIDE = (5.0, 10.0, 25.0)                    # plus the listed-grid neighbours on both sides
MIN_PAIRS = 6                                     # a month counts in the primary test with >= 6 primary pairs
MIN_MONTHS = 20                                   # fewer countable months: inconclusive (not a pass)
B = 20_000
SEED = 0
ALPHA = 0.05
DEV_LAST_EXPIRY = hvol.DEV_LAST_EXPIRY            # 2025-12-31, for the by-period secondary

# costs (KILL_TEST.md, "Costs")
COST_FLOOR = 0.005          # the per-leg half-spread fraction never goes below 0.5% of the price
COST_EXPIRY = "2027-01-15"  # the snapshot uses the ATM call and put of this expiry
SNAP_CLOSE_DATE = "2026-12-08"                                      # "the last close" before the snapshot
SNAP_WINDOW_UTC = ("2026-12-09T15:30:00Z", "2026-12-09T20:30:00Z")  # 10:30-15:30 ET, first full session after the commit
HVOL_ROUND_TRIP = 0.05      # H_VOL's flat cost, for the sensitivity table


# ------------------------------------------------------------------------------- sample

def trade_start(t: str) -> pd.Timestamp | None:
    m = {x.ticker: x.trade_start for x in universe.members()}
    return pd.Timestamp(m[t]) if m.get(t) else None


def eligibility(ohlcv: pd.DataFrame, actions: dict) -> pd.DataFrame:
    """One row per universe name: the filter columns and the liquidity rank used by ``select_names``."""
    o = ohlcv.copy()
    o["date"] = pd.to_datetime(o["date"])
    first, last = o.groupby("ticker")["date"].min(), o.groupby("ticker")["date"].max()
    w = o[(o["date"] >= LIQ_FROM) & (o["date"] <= LIQ_TO)]
    dvol = (w["close"] * w["volume"]).groupby(w["ticker"]).median()
    px = o.set_index(["ticker", "date"])["close"]
    rows = []
    for t in universe.tickers():
        f = first.get(t)
        ts = trade_start(t)
        if f is not None and ts is not None:
            f = max(f, ts)
        a = actions.get(t, {"splits": [], "dividends": []})
        splits = [s for s in a["splits"] if ACTIONS_FROM <= s[0] <= ACTIONS_TO and float(s[1]) not in (0.0, 1.0)]
        divs = a["dividends"]
        special = []
        if divs:
            med = float(np.median([float(v) for _, v in divs]))
            for d, v in divs:
                if not ACTIONS_FROM <= d <= ACTIONS_TO:
                    continue
                c = px.get((t, pd.Timestamp(d)), np.nan)
                if float(v) > SPECIAL_DIV_MULT * med or (np.isfinite(c) and float(v) / c > SPECIAL_DIV_YIELD):
                    special.append(d)
        rows.append({"ticker": t, "first": f, "last": last.get(t), "dvol": float(dvol.get(t, np.nan)),
                     "hvol10": t in hvol.NAMES, "splits": len(splits), "special_dividends": len(special)})
    df = pd.DataFrame(rows).set_index("ticker")
    df["eligible"] = (~df["hvol10"] & (df["first"] <= pd.Timestamp(FIRST_SESSION_BY))
                      & (df["last"] >= pd.Timestamp(TRADES_THROUGH)) & (df["splits"] == 0)
                      & (df["special_dividends"] == 0) & df["dvol"].notna())
    return df.sort_values("dvol", ascending=False)


def select_names(ohlcv: pd.DataFrame, actions: dict) -> tuple[str, ...]:
    df = eligibility(ohlcv, actions)
    return tuple(df[df["eligible"]].index[:N_NAMES])


def strike_candidates(spot: float) -> list[float]:
    """H_VOL's round(S/g)*g candidates plus the floor and ceiling on the 5, 10 and 25 grids,
    nearest first, lower strike first on ties."""
    ks = {round(spot / g) * g for g in GRIDS_ROUND}
    for g in GRIDS_SIDE:
        ks |= {math.floor(spot / g) * g, math.ceil(spot / g) * g}
    ks = {round(k, 4) for k in ks if k > 0}
    return sorted(ks, key=lambda k: (abs(k - spot), k))


def kstr(k: float) -> str:
    return f"{float(k):.4f}"


def signal_session(sessions: pd.DatetimeIndex, trade: pd.Timestamp) -> pd.Timestamp:
    return sessions[sessions.get_loc(trade) - 1]


def build_tasks(close: pd.DataFrame, names=NAMES) -> list[dict]:
    sessions = close.index
    rows = []
    for e in hvol.expiries(sessions, FIRST_MONTH, LAST_MONTH):
        trade = hvol.entry_session(sessions, e)
        sig = signal_session(sessions, trade)
        for n in names:
            s = float(close.loc[sig, n])
            rows.append({"name": n, "expiry": str(e.date()), "signal_date": str(sig.date()),
                         "trade_date": str(trade.date()), "spot_signal": round(s, 4),
                         "candidates": [kstr(k) for k in strike_candidates(s)]})
    return rows


# ------------------------------------------------------------------------------- raw calls

TOOLS = ("get_option_instruments", "get_option_historicals", "get_option_quotes")


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def parse_result(text: str) -> dict:
    """A tool result's JSON payload. A result too large to show arrives as the harness's notice
    naming the file it was saved to, holding the payload itself or a list of text parts; that file
    is read, and its path and SHA-256 are kept beside the payload. A missing saved file raises (the
    call must be repeated). Any other text that is not JSON is kept as 'unparsed'."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = SAVED.search(text)
    if not m:
        return {"unparsed": text[:2000]}
    path = Path(m.group(1))
    if not path.exists():
        raise FileNotFoundError(f"saved tool result {path} is missing; repeat the call")
    raw = path.read_bytes()
    meta = {"saved_file": str(path), "saved_sha256": hashlib.sha256(raw).hexdigest()}
    try:
        doc = json.loads(raw)
        if isinstance(doc, list):
            doc = json.loads("".join(p.get("text", "") for p in doc if isinstance(p, dict)))
    except (json.JSONDecodeError, AttributeError, TypeError):
        return {"unparsed": text[:2000], **meta}
    return {**doc, **meta} if isinstance(doc, dict) else {"unparsed": text[:2000], **meta}


def transcript_calls(path: Path) -> list[dict]:
    """Every Robinhood option call in one transcript: tool, input, parsed result."""
    uses, out = {}, []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = (ev.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                tool = str(b.get("name", "")).split("__")[-1]
                if tool in TOOLS:
                    uses[b.get("id")] = (tool, b.get("input") or {})
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                tool, inp = uses.pop(b["tool_use_id"])
                res = parse_result(_result_text(b.get("content")))
                out.append({"tool": tool, "input": inp, "result": res, "is_error": bool(b.get("is_error")),
                            "source": Path(path).name, "tool_use_id": b["tool_use_id"],
                            "ts": ev.get("timestamp")})
    return out


def extract(paths: list[Path], dest: Path = CALLS, tools=("get_option_instruments", "get_option_historicals")) -> int:
    """Append the calls found in ``paths`` to ``dest``, skipping tool_use ids already there."""
    seen = set()
    if dest.exists():
        seen = {json.loads(l)["tool_use_id"] for l in dest.read_text().splitlines() if l.strip()}
    n = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "a") as fh:
        for p in paths:
            for c in transcript_calls(p):
                if c["tool"] in tools and c["tool_use_id"] not in seen:
                    fh.write(json.dumps(c, sort_keys=True) + "\n")
                    seen.add(c["tool_use_id"])
                    n += 1
    return n


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


class Raw:
    """Lookup tables built from the raw calls."""

    def __init__(self, calls: list[dict], state: str = "expired"):
        self.types: dict[tuple, set] = {}              # (name, expiry, strike) -> option types queried
        self.ids: dict[tuple, dict[str, str]] = {}     # (name, expiry, strike) -> type -> instrument id
        self.bars: dict[str, dict[str, dict]] = {}     # id -> date -> bar
        self.covered: dict[str, list[tuple]] = {}      # id -> requested [start, end) date ranges
        self.errors = 0
        for c in calls:
            # an error, an unreadable result, or a body without a data object (a throttle or error
            # message) answers nothing: the lookups and bars it would have given stay unchecked
            if c.get("is_error") or "unparsed" in c["result"] or not isinstance(c["result"].get("data"), dict):
                self.errors += 1
                continue
            inp, data = c["input"], c["result"]["data"]
            if c["tool"] == "get_option_instruments":
                # a strike lookup: one name, one expiry, one strike, the given state, first page
                if inp.get("state") != state or not inp.get("strike_price") or inp.get("cursor"):
                    continue
                exps = str(inp.get("expiration_dates", "")).split(",")
                kind = inp.get("type")
                if len(exps) != 1 or kind not in (None, "", "call", "put") or data.get("next"):
                    continue
                key = (inp.get("chain_symbol"), exps[0].strip(), kstr(inp["strike_price"]))
                self.types.setdefault(key, set()).update({kind} if kind else {"call", "put"})
                for i in data.get("instruments", []):
                    if (i.get("chain_symbol") == key[0] and i.get("expiration_date") == key[1]
                            and kstr(i.get("strike_price", "nan")) == key[2] and i.get("type") in ("call", "put")
                            and (not kind or i.get("type") == kind)):
                        self.ids.setdefault(key, {})[i["type"]] = i["id"]
            elif c["tool"] == "get_option_historicals":
                if inp.get("interval") != "day":
                    continue
                start = str(inp.get("start_time", ""))[:10]
                end = str(inp.get("end_time", ""))[:10]
                if not start or not end:
                    continue
                # a range counts as fetched only for the ids the result actually answered
                returned = {r.get("instrument_id") for r in data.get("results", []) if isinstance(r, dict)}
                for i in inp.get("instrument_ids") or []:
                    if i in returned:
                        self.covered.setdefault(i, []).append((start, end))
                for r in data.get("results", []):
                    for bar in r.get("bars", []):
                        self.bars.setdefault(r["instrument_id"], {})[str(bar["begins_at"])[:10]] = bar

    def leg_ids(self, name, expiry, k) -> tuple[str | None, str | None] | None:
        """None until both types were looked up; then the call and put ids (None if not listed)."""
        key = (name, expiry, kstr(k))
        if not {"call", "put"} <= self.types.get(key, set()):
            return None
        ids = self.ids.get(key, {})
        return ids.get("call"), ids.get("put")

    def fetched(self, iid: str, day: str) -> bool:
        """A bar for the day came back, or a daily-bar call covered the day. A range's end is
        exclusive (a date is read as that day's 00:00Z, before the session)."""
        if day in self.bars.get(iid, {}):
            return True
        return any(s <= day < e for s, e in self.covered.get(iid, []))

    def real(self, iid: str, day: str) -> bool | None:
        """None if no call fetched that day; else whether its bar is a real price."""
        if not self.fetched(iid, day):
            return None
        bar = self.bars.get(iid, {}).get(day)
        if bar is None or bar.get("interpolated") is True:
            return False
        try:
            return float(bar["close_price"]) > TICK
        except (TypeError, ValueError, KeyError):
            return False

    def close(self, iid: str, day: str) -> float:
        return float(self.bars[iid][day]["close_price"])

    def carry(self, iid: str, s: str, t: str) -> dict:
        """How the trade-day bar compares with the signal-day bar (Amendment 1, reported only; it never
        drops a pair or moves a strike). same_close: identical closes. repeat: the bar looks carried
        forward, either the same open, high, low and close as the signal day, or a single price equal to
        the signal-day close. Either is cleared when the trade-day bar reports volume above zero.
        volume_reported: the trade-day bar has a non-null volume field (Robinhood's daily option bars
        have shown none); an unreadable value is reported but never counts as a trade."""
        bs, bt = self.bars[iid][s], self.bars[iid][t]

        def px(b, k):
            try:
                return float(b[f"{k}_price"])
            except (KeyError, TypeError, ValueError):
                return float("nan")

        vol = bt.get("volume")
        try:
            traded = vol is not None and float(vol) > 0
        except (TypeError, ValueError):             # an unreadable volume never counts as a trade
            traded = False
        same_close = px(bt, "close") == px(bs, "close")
        whole = same_close and all(px(bt, k) == px(bs, k) for k in ("open", "high", "low"))
        flat = same_close and px(bt, "open") == px(bt, "high") == px(bt, "low") == px(bt, "close")
        return {"same_close": bool(same_close and not traded), "repeat": bool((whole or flat) and not traded),
                "volume_reported": vol is not None}


def choose(raw: Raw, task: dict) -> dict:
    """The declared strike rule: the first candidate, nearest first, whose call and put both have a
    real bar on the signal day and on the trade day. 'unchecked' means collection must continue."""
    tried = []
    for k in task["candidates"]:
        legs = raw.leg_ids(task["name"], task["expiry"], k)
        if legs is None:
            return {**_ident(task), "status": "unchecked", "next_candidate": k, "tried": tried}
        c, p = legs
        if not (c and p):
            tried.append({"strike": k, "listed": False})
            continue
        flags = [raw.real(i, d) for i in (c, p) for d in (task["signal_date"], task["trade_date"])]
        if any(f is None for f in flags):
            return {**_ident(task), "status": "unchecked", "next_candidate": k, "tried": tried,
                    "need_bars": [c, p]}
        if all(flags):
            s, t = task["signal_date"], task["trade_date"]
            return {**_ident(task), "status": "ok", "strike": k, "call_id": c, "put_id": p,
                    "call_signal": raw.close(c, s), "put_signal": raw.close(p, s),
                    "call_trade": raw.close(c, t), "put_trade": raw.close(p, t),
                    "call_carry": raw.carry(c, s, t), "put_carry": raw.carry(p, s, t), "tried": tried}
        tried.append({"strike": k, "listed": True, "real": flags})
    return {**_ident(task), "status": "not_listed_at_signal", "tried": tried}


def _ident(task: dict) -> dict:
    return {k: task[k] for k in ("name", "expiry", "signal_date", "trade_date", "spot_signal")}


def build_records(tasks: list[dict], calls: list[dict]) -> list[dict]:
    raw = Raw(calls)
    return [choose(raw, t) for t in tasks]


def collection_health(calls: list[dict]) -> dict:
    """Counts of the collection's calls that answered nothing (errors, unreadable results, bodies
    without data), so a failed call is visible rather than read as 'not listed'."""
    return {"calls": len(calls), "unanswered": Raw(calls).errors,
            "is_error": sum(bool(c.get("is_error")) for c in calls),
            "unparsed": sum("unparsed" in c["result"] for c in calls),
            "results_saved_to_file": sum("saved_file" in c["result"] for c in calls)}


def follow_up(records: list[dict], tasks: list[dict]) -> list[dict]:
    """The tasks still unchecked, with the candidates from the first unchecked one on."""
    by = {(t["name"], t["expiry"]): t for t in tasks}
    out = []
    for r in records:
        if r["status"] == "unchecked":
            t = by[(r["name"], r["expiry"])]
            i = t["candidates"].index(r["next_candidate"])
            out.append({**t, "candidates": t["candidates"][i:]})
    return out


# ------------------------------------------------------------------------------- costs

def last_closes(day: str = SNAP_CLOSE_DATE) -> dict[str, float]:
    """Each name's close on ``day`` from the after-close Yahoo archive (data/raw/archive/trade)."""
    out = {}
    for n in NAMES:
        x = pd.read_parquet(protocol.RAW / "archive" / "trade" / f"{n}.parquet")
        row = x[pd.to_datetime(x["date"]) == pd.Timestamp(day)]
        if len(row) != 1 or not np.isfinite(float(row["close"].iloc[0])):
            raise RuntimeError(f"{n}: no close for {day} in the archive")
        out[n] = float(row["close"].iloc[0])
    return out


def build_snapshot_tasks(closes: dict[str, float]) -> list[dict]:
    """One task per name: the 2027-01-15 strikes to look up, nearest the last close first."""
    return [{"name": n, "expiry": COST_EXPIRY, "close_date": SNAP_CLOSE_DATE, "last_close": round(closes[n], 4),
             "candidates": [kstr(k) for k in strike_candidates(closes[n])]} for n in NAMES]


def quote_rows(result: dict) -> list[dict]:
    """The quote dicts in a get_option_quotes result. Robinhood nests each under
    data.results[].quote (beside a 'close' block); flat rows are accepted too."""
    data = (result or {}).get("data") or {}
    rows = data.get("results", data.get("quotes", [])) or []
    return [r["quote"] if isinstance(r.get("quote"), dict) else r for r in rows if isinstance(r, dict)]


def in_window(ts, window=SNAP_WINDOW_UTC) -> bool:
    """Whether a transcript timestamp lies inside the declared snapshot window."""
    try:
        t = pd.Timestamp(ts)
    except (TypeError, ValueError):
        return False
    if pd.isna(t) or t.tzinfo is None:
        return False
    return pd.Timestamp(window[0]) <= t <= pd.Timestamp(window[1])


def snapshot(quote_calls: list[dict], snap_tasks: list[dict], window=SNAP_WINDOW_UTC) -> dict[str, dict]:
    """The declared snapshot, per name. The strike is the first listed candidate (the listed strike
    nearest the last close), found from the active-state lookups in the snapshot transcript; each
    leg's quote is the first one for its instrument returned inside the window (window=None: any time).
    status: ok (with half_spread), unchecked (a lookup is missing), not_listed, or no_quote."""
    raw = Raw(quote_calls, state="active")
    first: dict[str, dict] = {}
    for c in sorted(quote_calls, key=_time_key):         # "first" by transcript time, not file order
        if c["tool"] != "get_option_quotes" or c.get("is_error"):
            continue
        if window is not None and not in_window(c.get("ts"), window):
            continue
        for q in quote_rows(c["result"]):
            iid = q.get("instrument_id")
            if iid and iid not in first:
                first[iid] = q
    out = {}
    for t in snap_tasks:
        rec = {"status": "not_listed"}
        for k in t["candidates"]:
            legs = raw.leg_ids(t["name"], t["expiry"], k)
            if legs is None:
                rec = {"status": "unchecked", "next_candidate": k}
                break
            c, p = legs
            if not (c and p):
                continue
            rec = {"status": "no_quote", "strike": k, "call_id": c, "put_id": p}
            fr = []
            for i in (c, p):
                q = first.get(i) or {}
                try:
                    bid, ask = float(q["bid_price"]), float(q["ask_price"])
                except (KeyError, TypeError, ValueError):
                    break
                if not (bid > 0 and ask >= bid):
                    break
                fr.append((ask - bid) / (ask + bid))
            if len(fr) == 2:
                rec.update(status="ok", half_spread=float(np.mean(fr)))
            break
        out[t["name"]] = rec
    return out


def _time_key(c: dict) -> tuple:
    """Order by transcript time; a call without a readable zoned time goes last (file order kept)."""
    try:
        t = pd.Timestamp(c.get("ts"))
    except (TypeError, ValueError):
        return (1, 0.0)
    if pd.isna(t) or t.tzinfo is None:
        return (1, 0.0)
    return (0, t.timestamp())


def snapshot_health(quote_calls: list[dict], window=SNAP_WINDOW_UTC) -> dict:
    """Counts of the snapshot's calls, so that a failed call cannot pass for the declared fallback."""
    bad = lambda c: bool(c.get("is_error")) or "unparsed" in c["result"] or not isinstance(c["result"].get("data"), dict)
    q = [c for c in quote_calls if c["tool"] == "get_option_quotes"]
    inw = [c for c in q if window is None or in_window(c.get("ts"), window)]
    return {"quote_calls": len(q), "quote_calls_in_window": len(inw),
            "quote_calls_in_window_failed": sum(bad(c) for c in inw),
            "results_saved_to_file": sum("saved_file" in c["result"] for c in quote_calls),
            "lookups_failed": sum(bad(c) for c in quote_calls if c["tool"] == "get_option_instruments")}


def cost_fractions(snap: dict[str, dict]) -> dict[str, float]:
    """Per-name f: the snapshot's mean half-spread fraction over the ATM call and put, floored at
    COST_FLOOR. A name without a usable quote pays the widest f any other name showed; with no
    usable quote at all there is nothing to take the widest of, and the read refuses."""
    got = {n: max(COST_FLOOR, r["half_spread"]) for n, r in snap.items() if r["status"] == "ok"}
    if not got:
        raise RuntimeError("no name has a usable snapshot quote; the declared fallback needs at least one")
    worst = max(got.values())
    return {n: got.get(n, worst) for n in NAMES}


def net_return(spot_T: float, K: float, call: float, put: float, f: float) -> float:
    """Buy both legs at close*(1+f); at expiry sell the in-the-money leg at intrinsic minus the
    same dollar half-spread, f*(call+put)/2, or abandon it if that is negative."""
    prem = (call + put) * (1.0 + f)
    exit_ = max(abs(spot_T - K) - f * (call + put) / 2.0, 0.0)
    return (exit_ - prem) / prem


def net_flat(spot_T: float, K: float, call: float, put: float, rt: float = HVOL_ROUND_TRIP) -> float:
    return hvol.straddle_net(spot_T, K, call, put, cost=rt)


# ------------------------------------------------------------------------------- pairs

def carry_flags(rec: dict) -> dict:
    """Amendment 1, for secondary S10 only: never a reason to drop a pair. equal_close_legs: how many
    of the pair's legs closed at the same price on the signal and trade days (on a tick grid this also
    happens between genuinely different sessions). carried_forward: a leg's trade-day bar looks
    carried forward from the signal day (Raw.carry: repeat), so one print could set both the sort and
    the entry price (H_VOL's HV-9). volume_reported_legs: legs whose trade-day bar has a volume field."""
    c = [rec.get(f"{leg}_carry") or {} for leg in ("call", "put")]
    return {"equal_close_legs": sum(bool(x.get("same_close")) for x in c),
            "carried_forward": any(bool(x.get("repeat")) for x in c),
            "volume_reported_legs": sum(bool(x.get("volume_reported")) for x in c)}


def pairs(records: list[dict], close: pd.DataFrame, r: pd.DataFrame, stilde, kappa20: float,
          earn: pd.DataFrame, cost: dict[str, float]) -> tuple[pd.DataFrame, dict]:
    sessions = close.index
    rows, excl = [], {}

    def drop(why):
        excl[why] = excl.get(why, 0) + 1

    for b in records:
        if b["status"] != "ok":
            drop(b["status"])
            continue
        n, e = b["name"], pd.Timestamp(b["expiry"])
        s, t = pd.Timestamp(b["signal_date"]), pd.Timestamp(b["trade_date"])
        S_s, S_t, S_T = float(close.loc[s, n]), float(close.loc[t, n]), float(close.loc[e, n])
        if not (np.isfinite(S_s) and np.isfinite(S_t) and np.isfinite(S_T)):
            drop("no_stock_close")
            continue
        if abs(S_s - float(b["spot_signal"])) > 1e-3 * S_s:
            raise ValueError(f"spot mismatch for {n} {b['expiry']}: {S_s} vs {b['spot_signal']}")
        K = float(b["strike"])
        Cs, Ps, Ct, Pt = (float(b[k]) for k in ("call_signal", "put_signal", "call_trade", "put_trade"))
        Ts, Tt = (e - s).days / options.YEAR, (e - t).days / options.YEAR
        ivc, ivp = options.implied_vol(Cs, S_s, K, Ts, "call", r=RATE), options.implied_vol(Ps, S_s, K, Ts, "put", r=RATE)
        if not (np.isfinite(ivc) and np.isfinite(ivp)):
            drop("no_arbitrage_signal")
            continue
        i_s, i_t, i_e = sessions.get_loc(s), sessions.get_loc(t), sessions.get_loc(e)
        h_s, h_t = int(i_e - i_s), int(i_e - i_t)
        st_s = kappa20 * float(stilde(h_s).loc[s, n])
        if not (np.isfinite(st_s) and st_s > 0):
            drop("no_forecast")
            continue
        life = r[n].iloc[i_s + 1: i_e + 1]
        rv_ok = len(life) == h_s and not life.isna().any()     # RV_tot is secondary only: never a reason to drop
        if n not in cost:
            drop("no_cost_snapshot")
            continue
        iv_s = 0.5 * (ivc + ivp)
        ivct, ivpt = options.implied_vol(Ct, S_t, K, Tt, "call", r=RATE), options.implied_vol(Pt, S_t, K, Tt, "put", r=RATE)
        st_t = kappa20 * float(stilde(h_t).loc[t, n])
        iv_t = 0.5 * (ivct + ivpt) if np.isfinite(ivct) and np.isfinite(ivpt) else float("nan")
        f = float(cost[n])
        rows.append({
            "name": n, "expiry": e, "month": str(e.to_period("M")),
            "period": "dev" if e <= DEV_LAST_EXPIRY else "2026",
            "signal": s, "trade": t, "S_s": S_s, "S_t": S_t, "S_T": S_T, "K": K,
            "call_s": Cs, "put_s": Ps, "call_t": Ct, "put_t": Pt,
            "h": h_s, "iv": iv_s, "iv_tot": iv_s * math.sqrt(Ts), "st_tot": st_s,
            "x": math.log(st_s / (iv_s * math.sqrt(Ts))),
            "x_same_day": (math.log(st_t / (iv_t * math.sqrt(Tt))) if np.isfinite(iv_t) and np.isfinite(st_t)
                           else float("nan")),
            "rv_tot": float(np.sqrt((life ** 2).sum())) if rv_ok else float("nan"),
            "earnings_in_life": bool(earn[n].iloc[i_s + 1: i_e + 1].any()),
            **carry_flags(b),                  # secondary S10 only
            "f": f,
            "net": net_return(S_T, K, Ct, Pt, f),
            "net_zero": net_return(S_T, K, Ct, Pt, 0.0),
            "net_2x": net_return(S_T, K, Ct, Pt, 2.0 * f),
            "net_hvol": net_flat(S_T, K, Ct, Pt),
            "parity_resid": ((Ct - Pt) - (S_t - K * math.exp(-RATE * Tt))) / (Ct + Pt),
        })
    return pd.DataFrame(rows), excl


VENDOR_COLS = ("S_s", "S_t", "S_T", "K", "call_s", "put_s", "call_t", "put_t")


# ------------------------------------------------------------------------------- tests

def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def monthly(df: pd.DataFrame, signal: str = "x", outcome: str = "net", min_pairs: int = MIN_PAIRS) -> pd.DataFrame:
    """Per countable month: n, Spearman(signal, outcome), and the tercile groups' mean outcomes."""
    rows = []
    for m, g in df.dropna(subset=[signal, outcome]).groupby("month"):
        n = len(g)
        if n < min_pairs:
            continue
        gs = g.sort_values(signal, kind="mergesort")
        k = n // 3
        top, bot = gs[outcome].iloc[n - k:], gs[outcome].iloc[:k]
        rows.append({"month": m, "n": n, "rho": _spearman(g[signal].to_numpy(), g[outcome].to_numpy()),
                     "top": float(top.mean()), "bottom": float(bot.mean()), "spread": float(top.mean() - bot.mean()),
                     "k": k})
    return pd.DataFrame(rows)


def _boot_idx(G: int, B_: int | None = None, seed: int | None = None) -> np.ndarray:
    return np.random.default_rng(SEED if seed is None else seed).integers(0, G, size=(B if B_ is None else B_, G))


def boot_mean(values: np.ndarray, weights: np.ndarray | None = None, B_: int | None = None,
              seed: int | None = None) -> dict:
    """Weighted mean over months, with the null-centred month bootstrap: p = (1 + #{d* - d >= d}) / (1 + B).
    B and the seed default to the module's values at call time (B = 20,000, seed 0)."""
    B_ = B if B_ is None else B_
    seed = SEED if seed is None else seed
    v = np.asarray(values, float)
    w = np.ones_like(v) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(v)
    v, w = v[ok], w[ok]
    G = len(v)
    if G == 0:
        return {"months": 0}
    d0 = float((v * w).sum() / w.sum())
    idx = _boot_idx(G, B_, seed)
    d = (v[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return {"months": G, "estimate": d0, "se": float(d.std(ddof=1)),
            "p_one_sided": float((1 + np.sum(d - d0 >= d0)) / (1 + B_)),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def _std_ranks(v: np.ndarray) -> np.ndarray:
    """Average ranks (ties share a rank), centred and scaled to mean 0 and population SD 1."""
    a = pd.Series(v).rank().to_numpy()
    a = a - a.mean()
    s = math.sqrt(float((a ** 2).mean()))
    return a / s if s > 0 else np.full(len(a), np.nan)


def two_way_t(df: pd.DataFrame, signal: str = "x", outcome: str = "net", min_pairs: int = MIN_PAIRS) -> dict:
    """Amendment 1, secondary S11 (reported only; the draft's binding P1b): P1's estimate with a
    two-way (expiry month, name) cluster-robust t.

    P1's weighted mean of within-month Spearman correlations equals the weighted least-squares slope
    of each pair's within-month standardised rank of the outcome on its standardised rank of the
    signal, weight (n_m - 1)/n_m per pair, over the same months (>= min_pairs pairs, rho defined).
    The slope's variance is Cameron, Gelbach and Miller's (2011) two-way estimator from residual
    scores: V_month + V_name - V_pair, each one-way part with a G/(G - 1) factor, floored at the
    larger one-way variance (which also covers a non-positive two-way value). The one-sided p-value
    uses t with min(G_month, G_name) - 1 degrees of freedom. No resampling."""
    rows = []
    for m, g in df.dropna(subset=[signal, outcome]).groupby("month"):
        n = len(g)
        if n < min_pairs:
            continue
        zx, zy = _std_ranks(g[signal].to_numpy()), _std_ranks(g[outcome].to_numpy())
        if not (np.isfinite(zx).all() and np.isfinite(zy).all()):
            continue                                     # rho undefined: P1 drops the month as well
        rows += [(m, nm, (n - 1) / n, a, b) for nm, a, b in zip(g["name"], zx, zy)]
    if not rows:
        return {"months": 0}
    d = pd.DataFrame(rows, columns=["month", "name", "w", "zx", "zy"])
    H = float((d["w"] * d["zx"] ** 2).sum())
    beta = float((d["w"] * d["zx"] * d["zy"]).sum() / H)
    d["score"] = d["w"] * d["zx"] * (d["zy"] - beta * d["zx"])

    def one_way(key):
        s = d.groupby(key)["score"].sum() if key else d["score"]
        G = len(s)
        return G / (G - 1) * float((s ** 2).sum()) / H ** 2

    v_month, v_name, v_pair = one_way("month"), one_way("name"), one_way(None)
    v_two = v_month + v_name - v_pair
    v = max(v_two, v_month, v_name)
    used = "two_way" if v == v_two else ("month" if v == v_month else "name")
    g_m, g_n = int(d["month"].nunique()), int(d["name"].nunique())
    dof = min(g_m, g_n) - 1
    se = math.sqrt(v) if v > 0 else float("nan")
    t = beta / se if se > 0 else float("nan")
    p = float(stats.t.sf(t, dof)) if np.isfinite(t) and dof > 0 else float("nan")
    return {"estimate": beta, "se": se, "t": t, "dof": dof, "p_one_sided": p, "variance_used": used,
            "v_two_way": v_two, "v_month": v_month, "v_name": v_name, "v_pair": v_pair,
            # the floored s.e. over the month-only s.e. is >= 1 by construction; the unfloored ratio can show
            # a two-way s.e. below the month-only one
            "se_ratio_to_month_only": se / math.sqrt(v_month) if v_month > 0 and se > 0 else float("nan"),
            "se_ratio_unfloored": math.sqrt(v_two / v_month) if v_two > 0 and v_month > 0 else float("nan"),
            "months": g_m, "names": g_n, "pairs": int(len(d))}


def p1_estimate(df: pd.DataFrame, signal: str = "x", outcome: str = "net", min_pairs: int = MIN_PAIRS) -> float:
    """P1's point estimate alone: the (n - 1)-weighted mean of the within-month Spearman correlations
    over the months with >= min_pairs pairs and a defined correlation (NaN if there are none)."""
    m = monthly(df, signal, outcome, min_pairs)
    if not len(m):
        return float("nan")
    ok = m["rho"].notna()
    w = (m["n"] - 1)[ok]
    return float((m["rho"][ok] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def _ranks_with_copies(v: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Average ranks when value v[i] enters c[b, i] times in replicate b (c: B x n, whole numbers).
    rank = (copies strictly below) + (copies equal, the value's own included, + 1) / 2, which is
    pandas' average rank of the expanded sample; ties between different pairs are averaged the same way."""
    below = (v[None, :] < v[:, None]).astype(float)     # below[i, k]: v[k] < v[i]
    equal = (v[None, :] == v[:, None]).astype(float)
    return c @ below.T + (c @ equal.T + 1.0) / 2.0


def _weighted_corr(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Per replicate, the Pearson correlation of a and b with each entry counted c times (NaN when
    either side is constant), equal to np.corrcoef on the expanded sample."""
    N = c.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = (c * a).sum(1) / N, (c * b).sum(1) / N
        da, db = a - ma[:, None], b - mb[:, None]
        sab, saa, sbb = (c * da * db).sum(1), (c * da * da).sum(1), (c * db * db).sum(1)
        return np.where((saa > 0) & (sbb > 0), sab / np.sqrt(saa * sbb), np.nan)


def name_bootstrap(df: pd.DataFrame, signal: str = "x", outcome: str = "net", min_pairs: int = MIN_PAIRS,
                   B_: int | None = None, seed: int | None = None) -> dict:
    """Amendment 1, secondary S12 (reported only): P1's estimate with a bootstrap over names.

    Each replicate draws the names with replacement and keeps every pair of each drawn name; a name
    drawn k times enters each of its months k times, and the months stay fixed. Within a month the
    Spearman correlation uses average ranks (a pair's copies tie with each other), the weight is n - 1
    counting copies, and a month counts with >= min_pairs pairs and a defined correlation, as in P1.
    p = (1 + #{d* - d >= d}) / (1 + B'), null-centred like P1's month bootstrap, over the B' replicates
    with a countable month (their number is reported; at KT1's size all B = 20,000 have one); seed 0.
    Months stay fixed, so p reflects clustering by name only: it over-rejects if the within-month
    relation varies by month (S11 allows for both). Also reported: the range of P1's estimate when each
    name, or each month, is left out in turn."""
    B_ = B if B_ is None else B_
    seed = SEED if seed is None else seed
    d = df.dropna(subset=[signal, outcome])
    names = sorted(d["name"].unique())
    G = len(names)
    d0 = p1_estimate(d, signal, outcome, min_pairs)
    if G < 2 or not np.isfinite(d0):
        return {"names": G, "estimate": d0}
    idx = _boot_idx(G, B_, seed)
    counts = np.zeros((B_, G))
    np.add.at(counts, (np.repeat(np.arange(B_), G), idx.ravel()), 1.0)
    pos = {nm: i for i, nm in enumerate(names)}
    num, den = np.zeros(B_), np.zeros(B_)
    for _, g in d.groupby("month"):
        c = counts[:, g["name"].map(pos).to_numpy()]
        rho = _weighted_corr(_ranks_with_copies(g[signal].to_numpy(float), c),
                             _ranks_with_copies(g[outcome].to_numpy(float), c), c)
        N = c.sum(1)
        ok = (N >= min_pairs) & np.isfinite(rho)
        num += np.where(ok, (N - 1) * np.nan_to_num(rho), 0.0)
        den += np.where(ok, N - 1, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dstar = np.where(den > 0, num / den, np.nan)
    fin = np.isfinite(dstar)
    loo_n = {nm: p1_estimate(d[d["name"] != nm], signal, outcome, min_pairs) for nm in names}
    loo_m = {mo: p1_estimate(d[d["month"] != mo], signal, outcome, min_pairs) for mo in sorted(d["month"].unique())}

    def span(x: dict) -> dict:
        s = pd.Series(x, dtype=float).dropna()
        return ({"min": float(s.min()), "min_without": str(s.idxmin()), "max": float(s.max()),
                 "max_without": str(s.idxmax())} if len(s) else {})

    return {"names": G, "estimate": d0, "se": float(np.std(dstar[fin], ddof=1)) if fin.sum() > 1 else float("nan"),
            "p_one_sided": float((1 + np.sum(dstar[fin] - d0 >= d0)) / (1 + fin.sum())),
            "replicates_without_a_countable_month": int((~fin).sum()),
            "leave_one_name_out": span(loo_n), "leave_one_month_out": span(loo_m)}


def primary(df: pd.DataFrame) -> dict:
    """KT1's decision, as declared in KILL_TEST.md: pass = P1 and P2 and P3. df: the pairs of the
    primary sample (no earnings in life). Amendment 1 (adopted 2026-12-09) leaves this unchanged; its
    checks are the reported secondaries S10-S12 and the labels, which never decide."""
    m = monthly(df)
    # a month counts if it has >= MIN_PAIRS pairs and a defined rank correlation (boot_mean drops the rest)
    countable = int(m["rho"].notna().sum()) if len(m) else 0
    if countable < MIN_MONTHS:
        return {"months": countable, "months_with_enough_pairs": int(len(m)), "inconclusive": True,
                "pass": False, "note": f"fewer than {MIN_MONTHS} countable months"}
    p1 = boot_mean(m["rho"].to_numpy(), (m["n"] - 1).to_numpy())
    top = boot_mean(m["top"].to_numpy())
    spread = boot_mean(m["spread"].to_numpy())
    P1 = bool(p1["estimate"] > 0 and p1["p_one_sided"] < ALPHA)
    P2 = bool(top["estimate"] > 0)
    P3 = bool(spread["estimate"] > 0)
    return {"months": countable, "months_with_enough_pairs": int(len(m)), "pairs": int(m["n"].sum()),
            "inconclusive": False,
            "P1_rank_correlation": p1, "P2_top_third_mean_net": top, "P3_tercile_spread": spread,
            "P1": P1, "P2": P2, "P3": P3, "pass": P1 and P2 and P3,
            "months_top_third_positive": int((m["top"] > 0).sum()),
            "months_spread_positive": int((m["spread"] > 0).sum()),
            "monthly": m.to_dict("records")}


def within_month_hilo(df: pd.DataFrame, flag: str = "hi", outcome: str = "net") -> dict:
    """The H_VOL threshold rule compared within months: sum_m w_m (mean_hi - mean_lo) / sum w_m,
    w_m = n_hi n_lo / n (the month-fixed-effects weights), month bootstrap."""
    rows, n_hi, n_lo = [], 0, 0
    for _, g in df.groupby("month"):
        hi, lo = g[g[flag]], g[~g[flag]]
        if len(hi) and len(lo):
            rows.append((hi[outcome].mean() - lo[outcome].mean(), len(hi) * len(lo) / len(g)))
            n_hi, n_lo = n_hi + len(hi), n_lo + len(lo)       # only the months that carry weight
    if not rows:
        return {"months": 0}
    a = np.array(rows)
    return {**boot_mean(a[:, 0], a[:, 1]), "n_hi": n_hi, "n_lo": n_lo}


def demean_by_name(df: pd.DataFrame, cols=("x", "net")) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = out[c] - out.groupby("name")[c].transform("mean")
    return out


def secondary(df_all: pd.DataFrame) -> dict:
    d = df_all.copy()
    d["hi"] = d["x"] >= 0
    ne = d[~d["earnings_in_life"]]
    out = {}
    m = monthly(d)
    out["S1_all_pairs_rank_correlation"] = boot_mean(m["rho"].to_numpy(), (m["n"] - 1).to_numpy()) if len(m) else {}
    # earnings-stratified: the correlation within each (month, earnings status) cell
    cells = []
    for (mo, ea), g in d.groupby(["month", "earnings_in_life"]):
        if len(g) >= 4:
            cells.append((mo, _spearman(g["x"].to_numpy(), g["net"].to_numpy()), len(g) - 1))
    if cells:
        c = pd.DataFrame(cells, columns=["month", "rho", "w"]).dropna()
        per_month = c.groupby("month").apply(lambda x: pd.Series({"rho": (x.rho * x.w).sum() / x.w.sum(),
                                                                   "w": x.w.sum()}), include_groups=False)
        out["S2_earnings_stratified_rank_correlation"] = boot_mean(per_month["rho"].to_numpy(), per_month["w"].to_numpy())
    ea = d[d["earnings_in_life"]]
    me = monthly(ea, min_pairs=4)
    out["S3_earnings_pairs_rank_correlation"] = (boot_mean(me["rho"].to_numpy(), (me["n"] - 1).to_numpy())
                                                 if len(me) else {"months": 0})
    out["S4_threshold_within_month_primary_sample"] = within_month_hilo(ne)
    out["S4_threshold_within_month_all_pairs"] = within_month_hilo(d)
    out["S4_threshold_pooled_H_VOL2_style"] = hvol.h_vol2(d, B=B, seed=SEED)
    out["S4_threshold_hi_group_mean_H_VOL3_style"] = hvol.h_vol3(d, B=B, seed=SEED)
    d5 = d.dropna(subset=["rv_tot"])
    out["S5_H_VOL1_regression"] = hvol.h_vol1(d5) if len(d5) else {}
    mn = monthly(demean_by_name(ne))
    out["S6_within_name_rank_correlation"] = boot_mean(mn["rho"].to_numpy(), (mn["n"] - 1).to_numpy()) if len(mn) else {}
    ms = monthly(ne, signal="x_same_day")
    out["S7_same_day_signal_rank_correlation"] = boot_mean(ms["rho"].to_numpy(), (ms["n"] - 1).to_numpy()) if len(ms) else {}
    for p in ("dev", "2026"):
        mp = monthly(ne[ne["period"] == p])
        out[f"S8_{p}_rank_correlation"] = boot_mean(mp["rho"].to_numpy(), (mp["n"] - 1).to_numpy()) if len(mp) else {}
    # costs: the money conditions under each cost model (primary sample)
    sens = {}
    for col, label in (("net_zero", "zero"), ("net", "snapshot"), ("net_hvol", "hvol_5pct_round_trip"),
                       ("net_2x", "twice_snapshot")):
        mc = monthly(ne, outcome=col)
        if not len(mc):
            sens[label] = {}
            continue
        ok = mc["rho"].notna()
        w = (mc["n"] - 1)[ok]
        sens[label] = {"top_third_mean": float(mc["top"].mean()), "tercile_spread": float(mc["spread"].mean()),
                       "rank_correlation": float((mc["rho"][ok] * w).sum() / w.sum()) if w.sum() else float("nan")}
    out["S9_cost_sensitivity"] = sens
    return out


def reported_checks(ne: pd.DataFrame) -> dict:
    """Amendment 1 (adopted 2026-12-09): S10-S12, reported only, each on the primary sample. analyse()
    runs them apart from S1-S9, and an error in one is recorded in its place and touches neither the
    others, S1-S9, nor the decision."""
    return {"S10_equal_close_pairs": _guarded(equal_close_check, ne),
            "S11_two_way_cluster_t": _guarded(two_way_t, ne),
            "S12_name_bootstrap": _guarded(name_bootstrap, ne)}


def _guarded(fn, *a, **k) -> dict:
    try:
        return fn(*a, **k)
    except Exception as e:                       # reported, never decisive
        return {"error": f"{type(e).__name__}: {e}"}


def equal_close_check(ne: pd.DataFrame) -> dict:
    """Amendment 1, secondary S10 (reported only): the primary pairs with a leg whose trade-day close
    equals its signal-day close, by number of legs; the pairs whose trade-day bar looks carried forward;
    the legs whose bars report a volume; and P1, P2 and P3 recomputed, by primary(), without the pairs
    with an equal close. Nothing is dropped from the primary sample."""
    legs = ne["equal_close_legs"].astype(int)
    keep = ne[legs == 0]
    again = primary(keep)
    return {"pairs": int(len(ne)), "equal_close_one_leg": int((legs == 1).sum()),
            "equal_close_both_legs": int((legs == 2).sum()),
            "share_with_an_equal_close": float((legs > 0).mean()) if len(ne) else float("nan"),
            "carried_forward": int(ne["carried_forward"].astype(bool).sum()),
            "legs_reporting_volume": int(ne["volume_reported_legs"].astype(int).sum()),
            "without_equal_close_pairs": {k: v for k, v in again.items() if k != "monthly"}}


def labels(prim: dict, sec: dict) -> dict:
    """Amendment 1: labels on a pass. They never change the decision; they set what the step-2 paper
    test must check. name_driven: S11's two-way t or S12's name bootstrap is not significant at ALPHA, or
    S6's within-name estimate is not above 0, so the pass may rest on lasting differences between the 30
    names (the paper test then reports results by name); it is True as soon as any available input meets
    its trigger, and None only when none does and an input is missing. equal_close_sensitive: some pair has an equal
    close and the pass does not survive without those pairs (S10): the reduced sample fails or is
    inconclusive (fewer than MIN_MONTHS countable months), recorded as equal_close_reduced_sample; the
    paper test must then take its prices from quotes. None when there is no pass, or when a needed
    secondary is missing or failed."""
    if not prim.get("pass"):
        return {"name_driven": None, "equal_close_sensitive": None, "equal_close_reduced_sample": None,
                "note": "labels apply to a pass only"}
    s6, s11, s12 = (sec.get(k) or {} for k in ("S6_within_name_rank_correlation", "S11_two_way_cluster_t",
                                                "S12_name_bootstrap"))
    s10 = (sec.get("S10_equal_close_pairs") or {})
    def num(x):
        return float(x) if isinstance(x, (int, float, np.integer, np.floating)) and np.isfinite(x) else None

    est6, p11, p12 = num(s6.get("estimate")), num(s11.get("p_one_sided")), num(s12.get("p_one_sided"))
    fired = (est6 is not None and est6 <= 0) or (p11 is not None and p11 >= ALPHA) or (p12 is not None and p12 >= ALPHA)
    # True as soon as any available input meets its trigger; None only if none does and one is missing
    name_driven = True if fired else (None if None in (est6, p11, p12) else False)
    w = s10.get("without_equal_close_pairs")
    flagged = s10.get("equal_close_one_leg", 0) + s10.get("equal_close_both_legs", 0) if w is not None else None
    sensitive = None if w is None else bool(flagged and not w.get("pass", False))
    reduced = (None if w is None else "inconclusive" if w.get("inconclusive")
               else "pass" if w.get("pass") else "fail")
    return {"name_driven": name_driven, "equal_close_sensitive": sensitive, "equal_close_reduced_sample": reduced,
            "note": "never changes the decision; sets what the step-2 paper test must check"}


def describe(df: pd.DataFrame) -> dict:
    return {"n": int(len(df)), "names": int(df["name"].nunique()), "months": int(df["month"].nunique()),
            "share_earnings_in_life": float(df["earnings_in_life"].mean()),
            "median_iv": float(df["iv"].median()),
            "mean_log_rv_over_iv": float(np.log(df["rv_tot"] / df["iv_tot"]).mean()),
            "mean_x": float(df["x"].mean()), "share_x_ge_0": float((df["x"] >= 0).mean()),
            "mean_net_all": float(df["net"].mean()), "median_net_all": float(df["net"].median()),
            "net_quantiles": {str(q): float(df["net"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "share_losing_more_than_90pct": float((df["net"] < -0.9).mean()),
            "median_cost_f": float(df["f"].median()),
            "median_parity_resid": float(df["parity_resid"].median()),
            "median_abs_parity_resid": float(df["parity_resid"].abs().median())}


def analyse(df: pd.DataFrame) -> dict:
    """The primary test and the reported secondaries. No pairs, or too few countable months, is
    inconclusive. A secondary that fails is recorded as an error and cannot block the decision."""
    if not len(df):
        prim = {"months": 0, "inconclusive": True, "pass": False, "note": "no pairs"}
        return {"describe_all": {}, "describe_primary": {}, "secondary": {}, "primary": prim,
                "labels": labels(prim, {})}
    ne = df[~df["earnings_in_life"]].reset_index(drop=True)
    try:
        sec = secondary(df)
    except Exception as e:                       # reported, never decisive
        sec = {"error": f"{type(e).__name__}: {e}"}
    sec.update(reported_checks(ne))              # Amendment 1's checks survive a failure in S1-S9
    prim = primary(ne)
    return {"describe_all": describe(df), "describe_primary": describe(ne) if len(ne) else {},
            "primary": prim, "secondary": sec, "labels": _guarded(labels, prim, sec),
            "notes": {"parity_resid": "from the trade-day closes with q = 0, as a share of C + P; "
                                      "dividend payers show a signed residual"}}


# ------------------------------------------------------------------------------- run once

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_lock() -> dict:
    """Refuse unless the lock lists exactly the five raw inputs, each still matches it, and the task
    list and corporate actions match the hashes KILL_TEST.md declared before collection."""
    lock = json.loads(LOCK.read_text())["sha256"]
    want = sorted(p.name for p in LOCK_FILES)
    if sorted(lock) != want:
        raise RuntimeError(f"{LOCK.relative_to(ROOT)} must list exactly {want}; it lists {sorted(lock)}")
    now = {f: sha256(RAW / f) for f in want}
    bad = sorted(f for f in want if lock[f] != now[f])
    if bad:
        raise RuntimeError(f"inputs differ from {LOCK.relative_to(ROOT)}: {bad}")
    declared = {TASKS.name: TASKS_SHA256, ACTIONS.name: ACTIONS_SHA256}
    off = sorted(f for f, h in declared.items() if now[f] != h)
    if off:
        raise RuntimeError(f"{off} differ from the SHA-256s declared in KILL_TEST.md")
    return now


def input_provenance() -> dict:
    """Refuse unless the inputs outside the lock are the declared ones: the price and fear-panel files
    (config/trading_inputs.json), the earnings calendar and the kappa file. Returns their hashes."""
    manifest = protocol.check_inputs()
    found = {"earnings calendar": (sha256(CALENDAR), CALENDAR_SHA256),
             "sizing calibration": (sha256(KAPPA_FILE), KAPPA_FILE_SHA256)}
    off = sorted(k for k, (now, want) in found.items() if now != want)
    if off:
        raise RuntimeError(f"{off} differ from the declared SHA-256s")
    kappa = float(json.loads(KAPPA_FILE.read_text())["kappa"]["20"])
    if round(kappa, 4) != KAPPA20_DECLARED:
        raise RuntimeError(f"kappa_20 = {kappa}, not the declared {KAPPA20_DECLARED}")
    return {"price_and_model_inputs": manifest, "earnings_calendar_sha256": found["earnings calendar"][0],
            "sizing_calibration_sha256": found["sizing calibration"][0], "kappa20": kappa}


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def code_state() -> dict:
    dirty = git("status", "--porcelain", "--untracked-files=all", "--", "research/options", "src/fearsignal")
    if dirty:
        raise RuntimeError("commit research/options and src/fearsignal before the read:\n" + dirty)
    return {"head": git("rev-parse", "HEAD"), "src_tree": git("rev-parse", "HEAD:src/fearsignal"),
            "options_tree": git("rev-parse", "HEAD:research/options")}


def prior_reads() -> int:
    """How many reads have started: a 'read started' line in the run log, or a result on disk."""
    n = RUNLOG.read_text().count("| read started |") if RUNLOG.exists() else 0
    return max(n, int(RESULT.exists()))


def output_paths() -> tuple[Path, Path]:
    """The first read writes kill_result.json and kill_pairs.csv; a rerun never overwrites them."""
    if not RESULT.exists():
        return RESULT, OUT / "kill_pairs.csv"
    k = 1
    while (OUT / f"kill_result_r{k}.json").exists():
        k += 1
    return OUT / f"kill_result_r{k}.json", OUT / f"kill_pairs_r{k}.csv"


def _runlog(line: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(RUNLOG, "a") as fh:
        fh.write(f"| {datetime.now(timezone.utc):%Y-%m-%d %H:%M} | {line} |\n")


def main(rerun_reason: str | None = None) -> dict:
    """Run KT1. Every refusal that needs no option outcome comes before the start is logged; once
    'read started' is written, the read counts, and another one needs a logged reason."""
    prior = prior_reads()
    if prior and not rerun_reason:
        raise RuntimeError("KT1 has already been read (or a read started); a rerun needs a logged reason")
    hashes = check_lock()
    code = code_state()
    provenance = input_provenance()
    close, r, stilde, kappa20, earn = hvol.inputs()
    if kappa20 != provenance["kappa20"]:
        raise RuntimeError("kappa_20 changed between the provenance check and the read")
    ohlcv = pd.read_parquet(protocol.RAW / "trade_ohlcv.parquet")
    if select_names(ohlcv, json.loads(ACTIONS.read_text())) != NAMES:
        raise RuntimeError("the declared names no longer follow from the selection rule")
    tasks = json.loads(TASKS.read_text())
    if tasks != build_tasks(close):
        raise RuntimeError("the task list no longer matches the sample definition")
    calls = _jsonl(CALLS)
    records = build_records(tasks, calls)
    status = pd.Series([x["status"] for x in records]).value_counts().to_dict()
    if status.get("unchecked"):
        raise RuntimeError(f"collection incomplete: {status}")
    quotes = _jsonl(QUOTES)
    snap = snapshot(quotes, json.loads(SNAP_TASKS.read_text()))
    if any(s["status"] == "unchecked" for s in snap.values()):
        raise RuntimeError("cost snapshot incomplete: " + str({n: s for n, s in snap.items() if s["status"] == "unchecked"}))
    health = snapshot_health(quotes)
    if not health["quote_calls_in_window"]:
        raise RuntimeError(f"no quote call inside the declared snapshot window: {health}")
    cost = cost_fractions(snap)                  # refuses when no name has a usable quote
    result_path, pairs_path = output_paths()
    _runlog(f"read started | {rerun_reason or 'first read'} | {code['head'][:12]}")
    df, excl = pairs(records, close, r, stilde, kappa20, earn, cost)
    res = {"test": "KT1", "read": {"rerun_reason": rerun_reason, "prior_reads": prior},
           "n_tasks": len(tasks), "record_status": {k: int(v) for k, v in status.items()},
           "collection_health": collection_health(calls),
           "excluded": excl, "n_pairs": int(len(df)), "kappa20": kappa20, "rate": RATE,
           "cost_fractions": cost, "cost_floor": COST_FLOOR, "snapshot_health": health,
           "cost_snapshot": {n: {k: s.get(k) for k in ("status", "strike", "half_spread")} for n, s in snap.items()},
           "inputs": hashes, "provenance": provenance, "code": code,
           "bootstrap": {"B": B, "seed": SEED}, **analyse(df)}
    res["decision"] = ("inconclusive" if res["primary"].get("inconclusive")
                       else "pass" if res["primary"]["pass"] else "fail")
    protocol.write_json(result_path, res)
    if len(df):
        keep = [c for c in df.columns if c not in VENDOR_COLS]
        out = df[keep].copy()
        for c in ("expiry", "signal", "trade"):
            out[c] = out[c].dt.date.astype(str)
        out.to_csv(pairs_path, index=False)
    _runlog(f"read completed | n={len(df)} | {res['decision']} | {result_path.name}")
    return res


def cli(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("names", help="print the selection table")
    t = sub.add_parser("tasks", help="write the task list (only before collection)")
    t.add_argument("--force", action="store_true")
    e = sub.add_parser("extract", help="copy option calls from transcripts into the raw file")
    e.add_argument("transcripts", nargs="+")
    e.add_argument("--quotes", action="store_true", help="the cost snapshot (to cost_quotes.jsonl)")
    sub.add_parser("status", help="apply the strike rule to the raw calls and count statuses")
    f = sub.add_parser("follow-up", help="write the tasks still unchecked")
    f.add_argument("dest")
    st = sub.add_parser("snapshot-tasks", help="write the cost snapshot's tasks from the last closes")
    st.add_argument("--force", action="store_true")
    sf = sub.add_parser("snapshot-follow-up", help="write the snapshot tasks still unchecked")
    sf.add_argument("dest")
    sub.add_parser("lock", help="write the inputs lock")
    rd = sub.add_parser("read", help="run KT1 once")
    rd.add_argument("--rerun-reason")
    a = ap.parse_args(argv)
    if a.cmd == "names":
        df = eligibility(pd.read_parquet(protocol.RAW / "trade_ohlcv.parquet"), json.loads(ACTIONS.read_text()))
        print(df.head(60).to_string())
        print("selected:", select_names(pd.read_parquet(protocol.RAW / "trade_ohlcv.parquet"),
                                        json.loads(ACTIONS.read_text())))
    elif a.cmd == "tasks":
        if TASKS.exists() and not a.force:
            raise SystemExit(f"{TASKS} exists")
        close = hvol.inputs()[0]
        tasks = build_tasks(close)
        TASKS.parent.mkdir(parents=True, exist_ok=True)
        TASKS.write_text(json.dumps(tasks, indent=1) + "\n")
        print(len(tasks), "tasks;", sha256(TASKS))
    elif a.cmd == "extract":
        if a.quotes:
            print(extract([Path(p) for p in a.transcripts], QUOTES,
                          tools=("get_option_instruments", "get_option_quotes")), "calls added to", QUOTES)
        else:
            print(extract([Path(p) for p in a.transcripts]), "calls added to", CALLS)
    elif a.cmd == "status":
        calls = _jsonl(CALLS) if CALLS.exists() else []
        recs = build_records(json.loads(TASKS.read_text()), calls)
        print("collection:", pd.Series([x["status"] for x in recs]).value_counts().to_dict())
        print("collection health:", collection_health(calls))
        if SNAP_TASKS.exists():
            quotes = _jsonl(QUOTES) if QUOTES.exists() else []
            snap = snapshot(quotes, json.loads(SNAP_TASKS.read_text()))
            print("snapshot:", pd.Series([s["status"] for s in snap.values()]).value_counts().to_dict(),
                  {n: s["status"] for n, s in snap.items() if s["status"] != "ok"})
            print("snapshot health:", snapshot_health(quotes))
        print("reads started so far:", prior_reads())
    elif a.cmd == "follow-up":
        tasks = json.loads(TASKS.read_text())
        fu = follow_up(build_records(tasks, _jsonl(CALLS) if CALLS.exists() else []), tasks)
        Path(a.dest).write_text(json.dumps(fu, indent=1) + "\n")
        print(len(fu), "tasks to", a.dest)
    elif a.cmd == "snapshot-tasks":
        if SNAP_TASKS.exists() and not a.force:
            raise SystemExit(f"{SNAP_TASKS} exists")
        SNAP_TASKS.write_text(json.dumps(build_snapshot_tasks(last_closes()), indent=1) + "\n")
        print(len(NAMES), "snapshot tasks;", sha256(SNAP_TASKS))
    elif a.cmd == "snapshot-follow-up":
        st_ = json.loads(SNAP_TASKS.read_text())
        snap = snapshot(_jsonl(QUOTES) if QUOTES.exists() else [], st_)
        fu = [{**t, "candidates": t["candidates"][t["candidates"].index(snap[t["name"]]["next_candidate"]):]}
              for t in st_ if snap[t["name"]]["status"] == "unchecked"]
        Path(a.dest).write_text(json.dumps(fu, indent=1) + "\n")
        print(len(fu), "snapshot tasks to", a.dest)
    elif a.cmd == "lock":
        files = [p.name for p in LOCK_FILES]
        LOCK.write_text(json.dumps({"sha256": {f: sha256(RAW / f) for f in files},
                                    "rows": {f: len((RAW / f).read_text().splitlines()) for f in files},
                                    "written_utc": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"},
                                   indent=1) + "\n")
        print(LOCK.read_text())
    elif a.cmd == "read":
        res = main(a.rerun_reason)
        print(json.dumps({k: res[k] for k in ("decision", "n_pairs", "record_status", "excluded")}, indent=1))
        print(json.dumps({k: v for k, v in res["primary"].items() if k != "monthly"}, indent=1, default=str))


if __name__ == "__main__":
    cli()
