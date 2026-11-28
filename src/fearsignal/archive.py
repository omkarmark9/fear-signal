"""A per-ticker archive of the live pulls, so a name the vendor stops serving keeps its bars.

Every live refresh downloads again and overwrites its cache:
- `fearsignal live` writes data/raw/live.parquet (bars from 2026-11-02);
- `fearsignal trading-data` writes data/raw/trade_ohlcv_live.parquet (OHLCV from 2023-01-03).

The vendor can stop serving a ticker's history after a delisting, an acquisition or a
symbol change (universe.py lists six names lost this way). It can drop or blank part of a
history, or serve another company's history under a reused symbol. Without an archive such
a name would leave the prospective read with every one of its sample events. Acquisition
targets are the likely ones, and a takeover premium is a large loss for a bearish signal,
so the loss would not be neutral.

**The archived series** of each ticker is data/raw/archive/<kind>/<ticker>.parquet. Like all
vendor data it is git-ignored. It is the union of the pulls, built by ``update`` after each
live pull.

**A usable bar** has every price field of its kind finite and > 0: adjusted close, close and
low for the fear panel ("live"); open, high, low, close and adjusted close for the price
cache ("trade"). That is the rule the loaders apply.

**The new pull wins** wherever it has a usable bar, so revisions and provisional bars are
taken as the vendor now serves them, and the archive is never frozen by them.

**Archived bars fill dates the pull lacks** (a dropped, blanked or truncated history):
- Only sessions are filled: dates on which some name in the same pull has a usable bar, or
  that the archive holds for at least 90% of the universe (a vendor-wide gap). So a bar
  the vendor once served on a holiday or a closure day, and has since withdrawn, is never
  put back. Each update also purges such bars from the archive.
- Fills are put on the pull's price basis:
  - raw prices by the per-ticker split factor (volume the other way);
  - adjusted closes by the dividend factor of the five shared dates nearest each fill date,
    so a revised dividend shifts only the fills on its own side of the ex-date.

**A replaced history is never merged.** "Same company" is decided on raw closes, which
dividend revisions never move and a split moves by one constant. A pull is another
company's history (a reused symbol) when:
- it shares fewer than 3 usable dates with an archive that holds 3 or more; or
- fewer than half of the shared dates agree, within 0.1%, with the most common ratio of
  raw closes.

The archived series is then kept unchanged.

**Logs and writes.** Every decision other than a plain replacement is appended to
data/raw/archive/<kind>/log.jsonl. Files are written atomically (a temporary file, then a
rename), so an interrupted refresh cannot leave a broken file.

**At load,** ``merge`` applies the same rules to a cache, without writing anything:
- a ticker the pull lacks, or whose history was replaced, is taken from the archive, on
  sessions only;
- a ticker with dates to fill gets them.

If nothing changes, the pull is returned unchanged, as the same object.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import universe
from .data import RAW

ARCHIVE = RAW / "archive"
ARCHIVE_FROM = pd.Timestamp("2026-11-02")    # both live pulls cover every session from here
SAME_TOL = 1e-3                             # a shared date "agrees" if within 0.1% of the common ratio ...
SAME_SHARE = 0.5                            # ... and a history is the same company's if at least half agree
MIN_SHARED = 3                              # shared usable dates needed to call a pull the same company
NEAREST = 5                                 # shared dates whose dividend factor a fill takes
VENDOR_WIDE = 0.90                          # a date the archive holds for this share of names is a session
KINDS = {"live": {"price": ("adj_close", "close", "low"), "raw": ("close", "low"), "volume": ()},
         "trade": {"price": ("open", "high", "low", "close", "adj_close"),
                   "raw": ("open", "high", "low", "close"), "volume": ("volume",)}}


def _dir(kind: str):
    if kind not in KINDS:
        raise ValueError(kind)
    return ARCHIVE / kind


def _bars(df: pd.DataFrame | None, kind: str) -> pd.DataFrame:
    """The usable bars of one ticker's rows, indexed by date (every price field finite and > 0)."""
    cols = KINDS[kind]["price"]
    if df is None or not len(df) or any(c not in df.columns for c in cols):
        return pd.DataFrame(columns=list(cols), index=pd.DatetimeIndex([], name="date"))
    x = pd.DataFrame({c: df[c].to_numpy(float) for c in cols},
                     index=pd.DatetimeIndex(pd.to_datetime(df["date"]).to_numpy(), name="date"))
    ok = np.all([np.isfinite(x[c].to_numpy()) & (x[c].to_numpy() > 0) for c in cols], axis=0)
    x = x[ok]
    return x[~x.index.duplicated(keep="last")].sort_index()


def sessions(long: pd.DataFrame, kind: str) -> pd.DatetimeIndex:
    """The pull's calendar: dates on which at least one name has a usable bar."""
    cols = KINDS[kind]["price"]
    if not len(long):
        return pd.DatetimeIndex([])
    ok = np.all([np.isfinite(long[c].to_numpy(float)) & (long[c].to_numpy(float) > 0) for c in cols], axis=0)
    return pd.DatetimeIndex(pd.to_datetime(long.loc[ok, "date"]).unique()).sort_values()


def _common_ratio(r: np.ndarray) -> tuple[float, float]:
    """The ratio most others agree with (within SAME_TOL) and the share that agrees with it."""
    lr = np.sort(np.log(r))
    w = np.log1p(SAME_TOL)
    hi = np.searchsorted(lr, lr + w, side="right")
    lo = np.searchsorted(lr, lr - w, side="left")
    cnt = hi - lo
    i = int(np.argmax(cnt))
    return float(np.exp(lr[i])), float(cnt[i] / len(lr))


def compare(new: pd.DataFrame | None, old: pd.DataFrame, kind: str, allowed: pd.DatetimeIndex) -> dict:
    """How a newly pulled series relates to the archived one (see the module docstring).
    ``allowed``: the dates an archived bar may fill (sessions)."""
    a, b = _bars(new, kind), _bars(old, kind)
    fill = b.index.difference(a.index).intersection(allowed)
    if len(b) < MIN_SHARED or not len(a):
        return {"replaced": False, "a": a, "b": b, "fill": fill, "k_raw": 1.0, "shared": pd.DatetimeIndex([])}
    shared = a.index.intersection(b.index)
    if len(shared) < MIN_SHARED:
        return {"replaced": True, "why": f"the pull shares {len(shared)} usable dates with the archive, "
                                         f"fewer than {MIN_SHARED} (another history?)"}
    k_raw, agree = _common_ratio(a.loc[shared, "close"].to_numpy() / b.loc[shared, "close"].to_numpy())
    if agree < SAME_SHARE:
        return {"replaced": True,
                "why": f"raw closes are not a constant multiple of the archive's on {1 - agree:.0%} of "
                       f"{len(shared)} shared dates (another company's history?)"}
    return {"replaced": False, "a": a, "b": b, "fill": fill, "k_raw": k_raw, "shared": shared}


def _k_adj(c: dict) -> pd.Series:
    """Per fill date: the median adjusted-close ratio over the NEAREST shared dates."""
    sh = c["shared"]
    if not len(sh) or not len(c["fill"]):
        return pd.Series(1.0, index=c["fill"])
    r = (c["a"].loc[sh, "adj_close"] / c["b"].loc[sh, "adj_close"]).to_numpy()
    pos = np.searchsorted(sh.to_numpy(), c["fill"].to_numpy())
    out = []
    for p in pos:
        lo = max(0, min(int(p) - NEAREST // 2 - 1, len(sh) - NEAREST))
        out.append(float(np.median(r[lo:lo + NEAREST])))
    return pd.Series(out, index=c["fill"])


def _union(new: pd.DataFrame | None, old: pd.DataFrame, c: dict, kind: str) -> pd.DataFrame:
    """The pull, plus archived bars on the dates it lacks, put on the pull's basis."""
    od = old.assign(date=pd.to_datetime(old["date"]))
    add = od[od["date"].isin(c["fill"])].drop_duplicates("date", keep="last").copy()
    k = _k_adj(c).reindex(pd.DatetimeIndex(add["date"])).to_numpy()
    add["adj_close"] = add["adj_close"].to_numpy(float) * k
    for f in KINDS[kind]["raw"]:
        if f in add:
            add[f] = add[f] * c["k_raw"]
    for f in KINDS[kind]["volume"]:
        if f in add:
            add[f] = add[f] / c["k_raw"]
    if new is None or not len(new):
        return add.sort_values("date").reset_index(drop=True)
    nd = new.assign(date=pd.to_datetime(new["date"]))
    nd = nd[~nd["date"].isin(c["fill"])]                 # a pull's unusable row on a filled date gives way
    out = pd.concat([nd, add[[col for col in new.columns if col in add.columns]]], ignore_index=True)
    return out.sort_values("date").reset_index(drop=True)


def _resolve(new, old, kind: str, allowed: pd.DatetimeIndex):
    """The series to use for one ticker and why, or (new, None) when the pull is used as it is."""
    if old is None:
        return new, None
    if new is None:
        od = old.assign(date=pd.to_datetime(old["date"]))
        return od[od["date"].isin(allowed)].reset_index(drop=True), "absent from the pull"
    c = compare(new, old, kind, allowed)
    if c["replaced"]:
        od = old.assign(date=pd.to_datetime(old["date"]))
        return od[od["date"].isin(allowed)].reset_index(drop=True), "history replaced in the pull: " + c["why"]
    if len(c["fill"]):
        return _union(new, old, c, kind), f"{len(c['fill'])} bars filled from the archive"
    return new, None


def _allowed(long: pd.DataFrame, old: dict, kind: str) -> pd.DatetimeIndex:
    """Sessions an archived bar may occupy: the pull's calendar, plus dates the archive holds
    for at least VENDOR_WIDE of the universe."""
    cal = sessions(long, kind)
    counts = {}
    for df in old.values():
        for d in _bars(df, kind).index:
            counts[d] = counts.get(d, 0) + 1
    need = VENDOR_WIDE * len(universe.tickers())
    wide = pd.DatetimeIndex(sorted(d for d, n in counts.items() if n >= need))
    return cal.union(wide)


def _load(kind: str) -> dict:
    d = _dir(kind)
    return {t: pd.read_parquet(d / f"{t}.parquet") for t in universe.tickers() if (d / f"{t}.parquet").exists()}


def _write(df: pd.DataFrame, path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.reset_index(drop=True).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _log(kind: str, rows: list[dict]) -> None:
    if rows:
        with open(_dir(kind) / "log.jsonl", "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")


def update(long: pd.DataFrame, kind: str) -> dict:
    """Archive each universe ticker's series from a fresh pull (``long``: one row per date and ticker)."""
    d = _dir(kind)
    d.mkdir(parents=True, exist_ok=True)
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")
    old_all = _load(kind)
    allowed = _allowed(long, old_all, kind)
    have = set(long["ticker"])
    log, stored, kept, absent, filled, purged = [], 0, [], [], {}, {}
    for t in universe.tickers():
        f = d / f"{t}.parquet"
        old = old_all.get(t)
        new = long[long["ticker"] == t] if t in have else None
        if new is None:
            if old is not None:
                absent.append(t)
                keep, _ = _resolve(None, old, kind, allowed)
                gone = len(old) - len(keep)
                if gone:                               # bars on dates that are no session
                    purged[t] = gone
                    _write(keep, f)
                log.append({"pull_utc": when, "ticker": t, "action": "absent from the pull; archive kept",
                            **({"purged_non_sessions": gone} if gone else {})})
            continue
        use, why = _resolve(new, old, kind, allowed)
        if why is not None and why.startswith("history replaced"):
            kept.append(t)
            gone = len(old) - len(use)
            if gone:
                purged[t] = gone
                _write(use, f)
            log.append({"pull_utc": when, "ticker": t, "action": "archive kept", "why": why,
                        **({"purged_non_sessions": gone} if gone else {})})
            continue
        if old is None:
            log.append({"pull_utc": when, "ticker": t, "action": "first stored"})
        elif why is not None:
            filled[t] = why
            log.append({"pull_utc": when, "ticker": t, "action": "stored with filled bars", "why": why})
        _write(use, f)
        stored += 1
    _log(kind, log)
    return {"pull_utc": when, "stored": stored, "kept": kept, "absent": absent, "filled": filled, "purged": purged}


def merge(long: pd.DataFrame, kind: str) -> tuple[pd.DataFrame, dict]:
    """The pull, with names it lacks, histories it replaced and sessions it dropped restored from the archive."""
    d = _dir(kind)
    if not d.exists():
        return long, {"from_archive": {}}
    old_all = _load(kind)
    if not old_all:
        return long, {"from_archive": {}}
    allowed = _allowed(long, old_all, kind)
    have = set(long["ticker"])
    parts, used = {}, {}
    for t, old in old_all.items():
        new = long[long["ticker"] == t] if t in have else None
        use, why = _resolve(new, old, kind, allowed)
        if why is not None:
            parts[t] = use[[c for c in long.columns if c in use.columns]]
            used[t] = why
    if not used:
        return long, {"from_archive": {}}
    keep = long[~long["ticker"].isin(list(parts))]
    out = pd.concat([keep, *parts.values()], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["ticker", "date"]).reset_index(drop=True), {"from_archive": used}
