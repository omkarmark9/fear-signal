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

**A usable bar** has every price field its loader reads finite and > 0:
- the fear panel ("live"): adjusted close, close and low (data.to_panel masks any other bar);
- the price cache ("trade"): open, close and adjusted close. The trading model reads no
  high or low; they are kept, but a bar is never judged on them.
Both loaders drop a date on which no name has a usable bar.

**What is archived.** Only final bars of sessions:
- a bar dated on a weekend or on a day in the NYSE closure table (trading/calendar.py) is
  never archived;
- a bar of a session whose close plus 30 minutes had not passed when the pull started is
  provisional (a mid-session reading) and is never archived either.

**The new pull wins** wherever it has a usable bar, so revisions, and provisional bars in the
pull itself, are taken as the vendor now serves them. The archive is never frozen by them.

**Archived bars fill dates the pull lacks** (a dropped, blanked or truncated history):
- Only sessions are filled: dates on which some name in the same pull has a usable bar, and
  scheduled sessions (weekdays not in the closure table) that the archive holds for at
  least 90% of the names it held on any of the 10 archived sessions before (a vendor-wide
  gap; names that left the market do not count).
- Nothing is filled or served after the pull's last session: a later archived bar lies
  outside what the pull asked for, so the merged cache ends where the pull ends. Such bars
  stay archived until a pull covers their dates.
- So a bar the vendor once served on a weekend or a scheduled holiday is never put back, and
  each update purges any such bar (and any other archived bar on a date that is neither) from
  the archive, logging the dates. A bar on an unscheduled closure that the archive holds for
  90% of names cannot be told from a vendor-wide gap: the read leaves out the closures it
  declares (``merge(..., closed=...)``), merge reports every session it serves only from the
  archive (``archive_only_sessions``; the read refuses, undeclared, a sample session that both
  caches list), and ``drop_dates`` removes such bars by hand, with a logged reason.
- Fills are put on the pull's price basis:
  - raw prices by the per-ticker split factor (volume the other way);
  - adjusted closes by the dividend factor of their regime. The ratio of adjusted closes
    over the shared dates is constant within a run and steps where a dividend that differs
    between the pulls went ex. A fill takes the median of the five nearest dates of its run:
    the run of the nearest earlier shared date (the first run before any). When the step
    falls inside the gap the fill sits in, the archive's own dividend factor (adjusted close
    over close) places the fill on the later side if it equals the later shared date's. A
    revised dividend therefore shifts only the fills on its own side of the ex-date when it
    is the last ex-date the archive holds in the gap; fills between it and a later archive
    ex-date in the same gap take the earlier run (the pulls cannot tell which dividend was
    revised). A dividend the archive never knew cannot be placed inside a gap; its step goes
    at the gap's end.
  - A shared date whose raw close the pulls disagree on is a corrected print wherever it
    sits, the first and last included (a dividend never moves the raw close), and is left
    out; so is a single shared date that differs from both its neighbours, which agree.

**A replaced history is never merged.** "Same company" is decided on raw closes, which
dividend revisions never move and a split moves by one constant. A pull is another
company's history (a reused symbol) when:
- it shares fewer than 3 usable dates with an archive that holds 3 or more; or
- fewer than half of the shared dates agree, within 0.1%, with the most common ratio of
  raw closes.

The archived series is then kept unchanged.

**Logs and writes.** Every decision other than a plain replacement is appended to
data/raw/archive/<kind>/log.jsonl: names absent or kept, fills, purged dates, held-back bars
and dates dropped by hand. Files are written atomically (a temporary file, then a rename), so
an interrupted refresh cannot leave a broken file.

**At load,** ``merge`` applies the same rules to a cache, without writing anything:
- a ticker the pull lacks, or whose history was replaced, is taken from the archive, on
  sessions only and through the pull's last session;
- a ticker with dates to fill gets them.

If nothing changes, the pull is returned unchanged, as the same object.
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

from . import universe
from .data import RAW, common_ratio, ratio_runs

ARCHIVE = RAW / "archive"
ARCHIVE_FROM = pd.Timestamp("2026-11-02")    # both live pulls cover every session from here
SAME_TOL = 1e-3                             # a shared date "agrees" if within 0.1% of the common ratio ...
SAME_SHARE = 0.5                            # ... and a history is the same company's if at least half agree
MIN_SHARED = 3                              # shared usable dates needed to call a pull the same company
NEAREST = 5                                 # dates of its dividend run whose factor a fill takes
STEP_TOL = 1e-4                             # the adjusted-close ratio steps where it moves by more (the alignment's tol)
VENDOR_WIDE = 0.90                          # a scheduled session the archive holds for this share of names is a session ...
ALIVE_WINDOW = 10                           # ... of the names it held on any of the 10 archived sessions before it
KINDS = {"live": {"price": ("adj_close", "close", "low"), "raw": ("close", "low"), "volume": ()},
         "trade": {"price": ("open", "close", "adj_close"),
                   "raw": ("open", "high", "low", "close"), "volume": ("volume",)}}


def _dir(kind: str):
    if kind not in KINDS:
        raise ValueError(kind)
    return ARCHIVE / kind


def _bars(df: pd.DataFrame | None, kind: str) -> pd.DataFrame:
    """The usable bars of one ticker's rows, indexed by date (the kind's price fields finite and > 0)."""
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
    return common_ratio(r, SAME_TOL)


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
    """Per fill date: the median adjusted-close ratio over the NEAREST dates of its dividend run
    (see the module docstring)."""
    sh, fill = c["shared"], c["fill"]
    if not len(sh) or not len(fill):
        return pd.Series(1.0, index=fill)
    a, b = c["a"], c["b"]
    r = (a.loc[sh, "adj_close"] / b.loc[sh, "adj_close"]).to_numpy(float)
    # a shared date whose raw close the pulls disagree on is a corrected print, wherever it sits:
    # a dividend never moves the raw close
    qc = (a.loc[sh, "close"] / b.loc[sh, "close"]).to_numpy(float)
    lab = ratio_runs(r, STEP_TOL, corrected=np.abs(qc / c["k_raw"] - 1) > STEP_TOL)
    keep = np.flatnonzero(lab >= 0)
    fac = b["adj_close"] / b["close"]               # the archive's own dividend factor, by date
    shv = sh.to_numpy()
    out = []
    for d in fill:
        p = int(np.searchsorted(shv, np.datetime64(d)))          # shared dates before the fill
        before, after = keep[keep < p], keep[keep >= p]
        if not len(before):
            run = lab[after[0]]
        else:
            run = lab[before[-1]]
            if len(after) and lab[after[0]] != run:              # a step inside this gap
                fd, f0, f1 = float(fac.loc[d]), float(fac.loc[sh[before[-1]]]), float(fac.loc[sh[after[0]]])
                if abs(fd / f1 - 1) <= STEP_TOL < abs(fd / f0 - 1):
                    run = lab[after[0]]
        idx = np.flatnonzero(lab == run)
        near = idx[np.argsort(np.abs(idx - (p - 0.5)), kind="stable")[:NEAREST]]
        out.append(float(np.median(r[near])))
    return pd.Series(out, index=fill)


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
    """(series, why, filled dates) for one ticker; why is None when the pull is used as it is."""
    none = pd.DatetimeIndex([])
    if old is None:
        return new, None, none
    if new is None:
        od = old.assign(date=pd.to_datetime(old["date"]))
        return od[od["date"].isin(allowed)].reset_index(drop=True), "absent from the pull", none
    c = compare(new, old, kind, allowed)
    if c["replaced"]:
        od = old.assign(date=pd.to_datetime(old["date"]))
        return (od[od["date"].isin(allowed)].reset_index(drop=True), "history replaced in the pull: " + c["why"],
                none)
    if len(c["fill"]):
        return _union(new, old, c, kind), f"{len(c['fill'])} bars filled from the archive", c["fill"]
    return new, None, none


def _alive(old: dict, kind: str, held: pd.DatetimeIndex) -> dict:
    """Per archived session: the names the archive holds on any of the ALIVE_WINDOW archived
    sessions before it (the universe's size on the first). Names that left the market do not
    count, so departures cannot turn a vendor-wide gap into a non-session."""
    if not len(held):
        return {}
    m = pd.DataFrame(False, index=held, columns=sorted(old))
    for t, df in old.items():
        m.loc[m.index.intersection(_bars(df, kind).index), t] = True
    recent = m.shift(1, fill_value=False).astype(int).rolling(ALIVE_WINDOW, min_periods=1).max().sum(axis=1)
    out = recent.astype(float).to_dict()
    out[held[0]] = float(len(universe.tickers()))
    return out


def _allowed(long: pd.DataFrame, old: dict, kind: str, closed=None) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(store, serve): the dates an archived bar may stay on, and the dates it may be served on.

    - serve: the pull's calendar, plus scheduled sessions the archive holds for at least
      VENDOR_WIDE of the names it held on any of the ALIVE_WINDOW archived sessions before (the
      universe's size on the first archived session), through the pull's last session, less
      ``closed``;
    - store: serve, plus every archived scheduled session after the pull's last session,
      which the pull did not ask for and so cannot judge (it is kept, never purged by it)."""
    from .trading.calendar import scheduled
    cal = sessions(long, kind)
    counts = {}
    for df in old.values():
        for d in _bars(df, kind).index:
            counts[d] = counts.get(d, 0) + 1
    held = pd.DatetimeIndex(sorted(counts))
    held = held[scheduled(held)] if len(held) else held
    alive = _alive(old, kind, held)
    wide = pd.DatetimeIndex([d for d in held if counts[d] >= VENDOR_WIDE * alive[d]])
    if len(cal):
        last = cal.max()
        serve = cal.union(wide[wide <= last])
        store = serve.union(held[held > last])
    else:                                   # a pull with no usable bar judges nothing
        serve = store = held
    if closed is not None and len(closed):
        serve = serve.difference(pd.DatetimeIndex(pd.to_datetime(list(closed))))
    return store, serve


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


def _dates(df) -> set:
    return set(pd.to_datetime(df["date"])) if df is not None and len(df) else set()


def _days(ds) -> list[str]:
    return [str(pd.Timestamp(d).date()) for d in sorted(ds)]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def archivable(long: pd.DataFrame, pulled_utc) -> np.ndarray:
    """Rows the archive may store: final bars of scheduled sessions (see the module docstring)."""
    from .trading.calendar import final, scheduled
    d = pd.to_datetime(long["date"])
    return scheduled(d) & final(d, pulled_utc)


def update(long: pd.DataFrame, kind: str, pulled_utc=None) -> dict:
    """Archive each universe ticker's series from a fresh pull (``long``: one row per date and ticker).

    ``pulled_utc``: when the download started (default: now). Bars not yet final then, and bars on
    days the exchange is closed, are never archived."""
    d = _dir(kind)
    d.mkdir(parents=True, exist_ok=True)
    now = _now()
    when = now.isoformat(timespec="seconds")
    pulled = pd.Timestamp(pulled_utc) if pulled_utc is not None else now
    ok = archivable(long, pulled) if len(long) else np.zeros(0, bool)
    held_back = _days(set(pd.to_datetime(long.loc[~ok, "date"])))
    long = long[ok]
    old_all = _load(kind)
    store, _ = _allowed(long, old_all, kind)
    have = set(long["ticker"])
    log, stored, kept, absent, filled, purged = [], 0, [], [], {}, {}
    if held_back:
        log.append({"pull_utc": when, "action": "bars not archived (provisional, or no session)",
                    "pulled_utc": str(pulled), "dates": held_back})
    for t in universe.tickers():
        f = d / f"{t}.parquet"
        old = old_all.get(t)
        new = long[long["ticker"] == t] if t in have else None
        use, why, fills = _resolve(new, old, kind, store)
        gone = _days(_dates(old) - _dates(use)) if old is not None else []
        extra = {"purged": gone} if gone else {}
        if gone:
            purged[t] = len(gone)
        if new is None:
            if old is not None:
                absent.append(t)
                if gone:
                    _write(use, f)
                log.append({"pull_utc": when, "ticker": t, "action": "absent from the pull; archive kept", **extra})
            continue
        if why is not None and why.startswith("history replaced"):
            kept.append(t)
            if gone:
                _write(use, f)
            log.append({"pull_utc": when, "ticker": t, "action": "archive kept", "why": why, **extra})
            continue
        if old is None:
            log.append({"pull_utc": when, "ticker": t, "action": "first stored"})
        elif why is not None:
            filled[t] = why
            last = pd.to_datetime(new["date"]).max()
            beyond = [x for x in fills if x > last]
            log.append({"pull_utc": when, "ticker": t, "action": "stored with filled bars", "why": why,
                        **({"kept_after_the_pull_ends": len(beyond)} if beyond else {}), **extra})
        elif gone:
            log.append({"pull_utc": when, "ticker": t, "action": "stored", **extra})
        _write(use, f)
        stored += 1
    _log(kind, log)
    return {"pull_utc": when, "stored": stored, "kept": kept, "absent": absent, "filled": filled, "purged": purged,
            "held_back": held_back}


def merge(long: pd.DataFrame, kind: str, closed=None) -> tuple[pd.DataFrame, dict]:
    """The pull, with names it lacks, histories it replaced and sessions it dropped restored from
    the archive. ``closed``: declared closures, on which no archived bar is served."""
    d = _dir(kind)
    if not d.exists():
        return long, {"from_archive": {}}
    old_all = _load(kind)
    if not old_all:
        return long, {"from_archive": {}}
    _, serve = _allowed(long, old_all, kind, closed)
    have = set(long["ticker"])
    parts, used = {}, {}
    for t, old in old_all.items():
        new = long[long["ticker"] == t] if t in have else None
        use, why, _ = _resolve(new, old, kind, serve)
        if why is not None:
            parts[t] = use[[c for c in long.columns if c in use.columns]]
            used[t] = why
    if not used:
        return long, {"from_archive": {}}
    keep = long[~long["ticker"].isin(list(parts))]
    out = pd.concat([keep, *parts.values()], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    rep = {"from_archive": used}
    only = sessions(out, kind).difference(sessions(long, kind))
    if len(only):                                  # no name in the pull has a bar there
        rep["archive_only_sessions"] = _days(only)
    return out.sort_values(["ticker", "date"]).reset_index(drop=True), rep


def drop_dates(dates, reason: str, kinds=tuple(KINDS)) -> dict:
    """Remove every archived bar on ``dates`` (for example an unscheduled closure on which the
    vendor once served a placeholder for most names), with the reason logged."""
    if not reason or not str(reason).strip():
        raise ValueError("dropping archived dates needs a reason")
    ds = set(pd.to_datetime(list(dates)))
    when = _now().isoformat(timespec="seconds")
    out = {}
    for kind in kinds:
        n = 0
        for t, old in _load(kind).items():
            od = old.assign(date=pd.to_datetime(old["date"]))
            keep = od[~od["date"].isin(ds)]
            if len(keep) != len(od):
                n += len(od) - len(keep)
                _write(keep, _dir(kind) / f"{t}.parquet")
        if _dir(kind).exists():
            _log(kind, [{"pull_utc": when, "action": "dates dropped by hand", "dates": _days(ds), "bars": n,
                         "reason": str(reason)}])
        out[kind] = n
    return out
