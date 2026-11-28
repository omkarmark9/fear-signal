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
vendor data it is git-ignored. It is the union of every pull, built by ``update`` after each
live pull:
- **The new pull wins** wherever it has a usable bar, so revisions and provisional bars are
  taken as the vendor now serves them, and the archive is never frozen.
- **Archived bars fill only dates the pull lacks** (dropped, blanked or truncated history).
  They are put on the pull's price basis by per-ticker constants estimated on the dates both
  hold, as ``data.align_adjustment_basis`` does: one for adjusted prices (dividends), one for
  raw prices (splits; volume moves the other way).
- **A replaced history is never merged.** If the pull's prices are not a constant multiple
  of the archived ones on the dates both hold, it is another company's history (a reused
  symbol), and the archived series is kept unchanged. So is the case of a pull that shares
  no date with a non-empty archive. Fewer than half of the shared dates within 0.1% of the
  median ratio counts as "not a constant": a revision or a provisional bar moves one or two
  dates, a different company moves nearly all.
- Every decision other than a plain replacement is appended to
  data/raw/archive/<kind>/log.jsonl. Files are written atomically (a temporary file, then
  a rename), so an interrupted refresh cannot leave a broken file.

**At load,** ``merge`` applies the same rule to a cache, without writing anything:
- a ticker the pull lacks, or whose history was replaced, is taken whole from the archive;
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
SAME_TOL = 1e-3                             # a shared date "agrees" if within 0.1% of the median ratio ...
SAME_SHARE = 0.5                            # ... and a history is the same company's if at least half agree
KINDS = {"live": {"raw": ("close", "low"), "volume": ()},
         "trade": {"raw": ("open", "high", "low", "close"), "volume": ("volume",)}}


def _dir(kind: str):
    if kind not in KINDS:
        raise ValueError(kind)
    return ARCHIVE / kind


def _usable(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns or not len(df):
        return pd.Series(dtype=float)
    s = pd.Series(df[col].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(df["date"]).to_numpy()))
    return s[np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)].sort_index()


def _factor(a: pd.Series, b: pd.Series) -> tuple[float | None, float, int]:
    """Median ratio a/b over the dates both hold, the share of those dates within SAME_TOL of it,
    and the number of shared dates."""
    j = a.index.intersection(b.index)
    if not len(j):
        return None, 0.0, 0
    r = a.loc[j].to_numpy() / b.loc[j].to_numpy()
    k = float(np.median(r))
    return k, float(np.mean(np.abs(r / k - 1) <= SAME_TOL)), int(len(j))


def compare(new: pd.DataFrame, old: pd.DataFrame, kind: str) -> dict:
    """How a newly pulled series relates to the archived one (see the module docstring)."""
    a, b = _usable(new, "adj_close"), _usable(old, "adj_close")
    if not len(b):
        return {"replaced": False, "k_adj": 1.0, "k_raw": 1.0, "fill": pd.DatetimeIndex([])}
    if not len(a):
        return {"replaced": False, "k_adj": None, "k_raw": None, "fill": b.index, "why": "no usable bar in the pull"}
    k_adj, agree, n = _factor(a, b)
    if n == 0:
        return {"replaced": True, "why": "the pull shares no date with the archive (another history?)"}
    if agree < SAME_SHARE:
        return {"replaced": True,
                "why": f"prices are not a constant multiple of the archive's on {1 - agree:.0%} of {n} shared dates "
                       f"(another company's history?)"}
    k_raw, agree_raw, n_raw = _factor(_usable(new, "close"), _usable(old, "close"))
    if k_raw is None or agree_raw < SAME_SHARE:
        return {"replaced": True, "why": "raw prices are not a constant multiple of the archive's"}
    return {"replaced": False, "k_adj": k_adj, "k_raw": k_raw, "fill": b.index.difference(a.index)}


def _union(new: pd.DataFrame, old: pd.DataFrame, c: dict, kind: str) -> pd.DataFrame:
    """The pull, plus archived bars on the dates it lacks, put on the pull's basis."""
    if not len(c["fill"]):
        return new
    od = old.assign(date=pd.to_datetime(old["date"]))
    add = od[od["date"].isin(c["fill"])].copy()
    if c.get("k_adj") is not None:
        add["adj_close"] = add["adj_close"] * c["k_adj"]
        for f in KINDS[kind]["raw"]:
            if f in add:
                add[f] = add[f] * c["k_raw"]
        for f in KINDS[kind]["volume"]:
            if f in add:
                add[f] = add[f] / c["k_raw"]
    nd = new.assign(date=pd.to_datetime(new["date"]))
    nd = nd[~nd["date"].isin(c["fill"])]                 # a pull's unusable row on a filled date gives way
    out = pd.concat([nd, add[[col for col in new.columns if col in add.columns]]], ignore_index=True)
    return out.sort_values("date").reset_index(drop=True)


def _resolve(new: pd.DataFrame | None, old: pd.DataFrame | None, kind: str) -> tuple[pd.DataFrame | None, str | None]:
    """The series to use for one ticker and why, or (new, None) when the pull is used as it is."""
    if old is None:
        return new, None
    if new is None:
        return old, "absent from the pull"
    c = compare(new, old, kind)
    if c["replaced"]:
        return old, "history replaced in the pull: " + c["why"]
    if len(c["fill"]):
        return _union(new, old, c, kind), f"{len(c['fill'])} bars filled from the archive"
    return new, None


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
    have = set(long["ticker"])
    log, stored, kept, absent, filled = [], 0, [], [], {}
    for t in universe.tickers():
        f = d / f"{t}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        new = long[long["ticker"] == t] if t in have else None
        if new is None:
            if old is not None:
                absent.append(t)
                log.append({"pull_utc": when, "ticker": t, "action": "absent from the pull; archive kept"})
            continue
        use, why = _resolve(new, old, kind)
        if why is not None and why.startswith("history replaced"):
            kept.append(t)
            log.append({"pull_utc": when, "ticker": t, "action": "archive kept", "why": why})
            continue
        if old is None:
            log.append({"pull_utc": when, "ticker": t, "action": "first stored"})
        elif why is not None:
            filled[t] = why
            log.append({"pull_utc": when, "ticker": t, "action": "stored with filled bars", "why": why})
        _write(use, f)
        stored += 1
    _log(kind, log)
    return {"pull_utc": when, "stored": stored, "kept": kept, "absent": absent, "filled": filled}


def merge(long: pd.DataFrame, kind: str) -> tuple[pd.DataFrame, dict]:
    """The pull, with names it lacks, histories it replaced and bars it dropped restored from the archive."""
    d = _dir(kind)
    if not d.exists():
        return long, {"from_archive": {}}
    have = set(long["ticker"])
    parts, used = {}, {}
    for t in universe.tickers():
        f = d / f"{t}.parquet"
        if not f.exists():
            continue
        new = long[long["ticker"] == t] if t in have else None
        use, why = _resolve(new, pd.read_parquet(f), kind)
        if why is not None:
            parts[t] = use[[c for c in long.columns if c in use.columns]]
            used[t] = why
    if not used:
        return long, {"from_archive": {}}
    keep = long[~long["ticker"].isin(list(parts))]
    out = pd.concat([keep, *parts.values()], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["ticker", "date"]).reset_index(drop=True), {"from_archive": used}
