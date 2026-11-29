"""Price data: download, cache, verify, and load as (date x ticker) panels.

The signal consumes exactly three fields per stock and day: adjusted close,
close, and low. The vendor's low is split-adjusted but not dividend-adjusted
(it is on the same basis as ``close``), so the dividend-and-split adjusted low
is ``low * adj_close / close``.

Why adjusted prices create no look-ahead: the vendor rescales the whole
history before each new ex-date by one constant. Every quantity used here is a
ratio of two prices on or before date t, so later rescalings cancel exactly.

Storage layout (``data/raw`` is git-ignored)::

    data/raw/dev.parquet          sessions 2023-01-03 .. 2025-12-31
    data/raw/holdout.parquet      sessions 2025-12-01 .. 2026-11-23 (frozen run only;
                                  December 2025 is the overlap that aligns the bases)
    data/raw/live.parquet         live pulls from 2026-11-02 (`fearsignal live`)
    data/raw/archive/<kind>/      per-ticker union of the live pulls (archive.py)
    data/manifest_<name>.json     committed: rows, tickers, date span, sha256
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import universe
from .config import (DEV_END, ERA_START, HOLDOUT_START, PROSPECTIVE_SESSIONS, PROSPECTIVE_START,
                     V3_ESTIMATION_END, HoldoutLocked, assert_dev, assert_era)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
FIELDS = ("adj_close", "close", "low")


@dataclass
class Panel:
    """Aligned (T x N) arrays on a common session calendar."""

    dates: pd.DatetimeIndex
    tickers: list[str]
    adj_close: np.ndarray
    close: np.ndarray
    low: np.ndarray

    @property
    def adj_low(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.low * (self.adj_close / self.close)

    def slice(self, start=None, end=None) -> "Panel":
        m = np.ones(len(self.dates), bool)
        if start is not None:
            m &= self.dates >= pd.Timestamp(start)
        if end is not None:
            m &= self.dates <= pd.Timestamp(end)
        return Panel(self.dates[m], list(self.tickers), self.adj_close[m], self.close[m], self.low[m])


# --------------------------------------------------------------------------- download

def download(name: str, start: str, end_exclusive: str, tickers: list[str] | None = None,
             manifest: bool = True) -> Path:
    """Download daily bars with yfinance and write ``data/raw/<name>.parquet``."""
    import yfinance as yf  # optional dependency

    tickers = tickers or universe.tickers()
    pulled = pd.Timestamp.now(tz="UTC")        # bars not final at this time are never archived

    def fetch(batch: list[str]) -> dict[str, pd.DataFrame]:
        raw = yf.download(
            batch, start=start, end=end_exclusive, auto_adjust=False, actions=False,
            progress=False, group_by="ticker", threads=True,
        )
        got = {}
        for t in batch:
            if t not in raw.columns.get_level_values(0):
                continue
            sub = raw[t][["Adj Close", "Close", "Low"]].dropna(how="all")
            if not sub.empty:
                got[t] = sub
        return got

    bars = fetch(tickers)
    for _ in range(2):  # transient vendor failures: retry the stragglers one by one
        for t in [t for t in tickers if t not in bars]:
            bars.update(fetch([t]))
    frames = []
    for t, sub in bars.items():
        sub = sub.rename(columns={"Adj Close": "adj_close", "Close": "close", "Low": "low"})
        sub.index = pd.DatetimeIndex(sub.index).tz_localize(None).normalize()
        sub = sub[~sub.index.duplicated(keep="last")]      # one bar per session (a duplicate would break the pivot)
        sub.index.name = "date"
        sub = sub.copy()
        sub["ticker"] = t
        frames.append(sub.reset_index())
    long = pd.concat(frames, ignore_index=True)
    long = long[["date", "ticker", *FIELDS]].sort_values(["ticker", "date"]).reset_index(drop=True)
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.parquet"
    long.to_parquet(path, index=False)
    if manifest:
        write_manifest(name, long)
    if name == "live":          # live pulls are archived per ticker (archive.py)
        from . import archive
        archive.update(long, "live", pulled_utc=pulled)
    return path


def _digest(long: pd.DataFrame) -> str:
    canon = long.sort_values(["ticker", "date"]).to_csv(index=False, float_format="%.6f")
    return hashlib.sha256(canon.encode()).hexdigest()


def write_manifest(name: str, long: pd.DataFrame) -> dict:
    man = {
        "name": name,
        "rows": int(len(long)),
        "tickers": sorted(long["ticker"].unique().tolist()),
        "first_date": str(long["date"].min().date()),
        "last_date": str(long["date"].max().date()),
        "sha256_csv_6dp": _digest(long),
    }
    (ROOT / "data" / f"manifest_{name}.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


def verify(name: str) -> bool:
    """True when the cached parquet matches its committed manifest hash.

    Reading the holdout file, even to hash it, requires a committed frozen spec.
    """
    if name != "dev":
        from .frozen import committed_spec_hash

        committed_spec_hash()
    man = json.loads((ROOT / "data" / f"manifest_{name}.json").read_text())
    long = pd.read_parquet(RAW / f"{name}.parquet")
    return _digest(long) == man["sha256_csv_6dp"]


# --------------------------------------------------------------------------- panels

def to_panel(long: pd.DataFrame) -> Panel:
    """Pivot long bars to a panel, apply listing overrides and the era rule."""
    long = long.copy()
    long["date"] = pd.to_datetime(long["date"])
    long = long[long["date"] >= ERA_START]
    starts = universe.table()["trade_start"].dropna()
    for t, d in starts.items():
        long = long[~((long["ticker"] == t) & (long["date"] < pd.Timestamp(d)))]
    order = [t for t in universe.tickers() if t in set(long["ticker"])]
    wide = {f: long.pivot(index="date", columns="ticker", values=f).reindex(columns=order) for f in FIELDS}
    dates = pd.DatetimeIndex(wide["close"].index)
    assert_era(dates)
    arr = {f: np.array(wide[f].to_numpy(dtype=float), copy=True) for f in FIELDS}
    # A bar is usable only if all three fields are positive and finite.
    bad = ~np.all([np.isfinite(arr[f]) & (arr[f] > 0) for f in FIELDS], axis=0)
    for f in FIELDS:
        arr[f][bad] = np.nan
    # a date on which no name has a usable bar is not a session (an empty vendor row)
    keep = ~bad.all(axis=1)
    if not keep.all():
        dates = dates[keep]
        arr = {f: arr[f][keep] for f in FIELDS}
    return Panel(dates, order, arr["adj_close"], arr["close"], arr["low"])


def load_dev_panel() -> Panel:
    """Development panel: 2023-01-03 .. 2025-12-31. Cannot contain 2026 data."""
    long = pd.read_parquet(RAW / "dev.parquet")
    long = long[pd.to_datetime(long["date"]) <= DEV_END]
    panel = to_panel(long)
    assert_dev(panel.dates)
    return panel


def load_holdout_panel(frozen_spec_sha256: str) -> Panel:
    """Full panel 2023-01-03 .. latest, for the single frozen holdout run.

    The caller must present the SHA-256 of ``config/frozen.json``; the file must
    be committed to git and unchanged in the working tree.
    """
    from .frozen import committed_spec_hash  # local import: avoids a cycle

    actual = committed_spec_hash()
    if frozen_spec_sha256 != actual:
        raise HoldoutLocked("frozen spec hash mismatch; holdout stays locked")
    dev = pd.read_parquet(RAW / "dev.parquet")
    hold = pd.read_parquet(RAW / "holdout.parquet")
    dev = dev[pd.to_datetime(dev["date"]) <= DEV_END]
    dev = align_adjustment_basis(dev, hold)
    hold = hold[pd.to_datetime(hold["date"]) >= HOLDOUT_START]
    long = pd.concat([dev, hold], ignore_index=True)
    return to_panel(long)


def common_ratio(r: np.ndarray, tol: float) -> tuple[float, float]:
    """The ratio most others agree with (within ``tol``) and the share that agrees with it."""
    lr = np.sort(np.log(np.asarray(r, float)))
    w = np.log1p(tol)
    hi = np.searchsorted(lr, lr + w, side="right")
    lo = np.searchsorted(lr, lr - w, side="left")
    cnt = hi - lo
    i = int(np.argmax(cnt))
    return float(np.exp(lr[i])), float(cnt[i] / len(lr))


def ratio_runs(r: np.ndarray, tol: float, corrected=None) -> np.ndarray:
    """Each element's run of a ratio series (date order), or -1 for a bar one pull corrected.

    A run ends where two consecutive kept elements differ by more than ``tol``. An interior
    element that differs from both neighbours, which agree with each other, is a corrected
    bar: no step, and in no run. ``corrected`` (a boolean mask) marks further elements as
    corrected wherever they sit, the first and last included; the rest are judged among
    themselves."""
    r = np.asarray(r, float)
    n = len(r)
    lab = np.full(n, -1)
    keep = np.ones(n, bool) if corrected is None else ~np.asarray(corrected, bool)
    if corrected is not None and not keep.any():
        keep = np.ones(n, bool)                 # nothing left to judge: judge them all
    idx = np.flatnonzero(keep)
    q = r[idx]
    m = len(q)
    out = np.zeros(m, bool)
    for i in range(1, m - 1):
        if (abs(q[i] / q[i - 1] - 1) > tol and abs(q[i] / q[i + 1] - 1) > tol
                and abs(q[i - 1] / q[i + 1] - 1) <= tol):
            out[i] = True
    run, prev = 0, None
    for i in range(m):
        if out[i]:
            continue
        if prev is not None and abs(q[i] / q[prev] - 1) > tol:
            run += 1
        lab[idx[i]], prev = run, i
    return lab


def align_adjustment_basis(dev: pd.DataFrame, hold: pd.DataFrame, tol: float = 1e-4,
                           notes: list | None = None) -> pd.DataFrame:
    """Put an earlier pull (``dev``) on a later pull's (``hold``) price basis.

    The pulls must overlap. Between pulls the vendor rescales history by one
    constant per ticker:
    - a dividend rescales adjusted closes only;
    - a split rescales close, low and adjusted close alike.
    Both constants are estimated on the overlap, per ticker, and applied to the
    earlier pull, so the first return after the overlap carries no change of
    basis. A ticker that has rows on both sides of the overlap but too few usable
    rows inside it cannot be aligned, which is an error, not a silent mix of
    bases. When nothing happened between pulls both constants are exactly 1 and
    the data are returned unchanged.

    **Which overlap rows count.** Those usable in full in both pulls, which is
    the rule ``to_panel`` applies: every field finite and > 0. A bar one pull has
    broken (a NaN close beside a stale low, as in the frozen pull's SNDK
    2026-11-23) therefore never makes two consistent pulls look different. If one
    pull lacks lows on EVERY overlap row of a ticker, lows are left out of the
    ticker's rule instead; closes and adjusted closes never are. Each ticker needs
    at least two usable rows, so its constants can be checked.

    **The split factor (raw closes and lows).** It is the ratio of raw closes that
    most overlap rows agree with, within ``tol``. Model 1 reads raw prices only as
    low / close, so the factor cancels; it is a same-history check. It refuses
    unless at least half of the rows agree with it, on closes and on lows alike
    (another company's history under the symbol, or a basis that shifts). A row
    that disagrees is a bar one pull corrected: it is listed in ``notes`` and
    changes nothing, because the panel takes the later pull only after the overlap.

    **The dividend factor (adjusted closes).** Only the junction's constant enters the
    panel: the earlier pull is used through the overlap and the later one after it. So the
    constant is taken from the last run of the adjusted-close ratio (the rows after its last
    step, or the last row alone), and every other pattern is listed in ``notes``, not refused:
    - a single row that differs from both neighbours, which agree, is a corrected print and
      is left out;
    - each step is listed: a dividend revised, added or dropped between the pulls with its
      ex-date inside the overlap, an ex-date the vendor moved, or prices corrected on
      adjacent rows (a corrected close moves the adjusted close with it).
    It refuses only when no junction constant exists: the rows of the last run spread by
    more than ``tol``. Another company's history refuses through the split factor.
    """
    ov = dev.merge(hold, on=["date", "ticker"], suffixes=("_d", "_h"))
    if ov.empty:
        raise ValueError("pulls do not overlap; cannot align the price basis")
    ov = ov.assign(date=pd.to_datetime(ov["date"])).sort_values(["ticker", "date"]).reset_index(drop=True)
    tick = ov["ticker"]
    good = {f"{f}{s}": np.isfinite(ov[f"{f}{s}"].to_numpy(float)) & (ov[f"{f}{s}"].to_numpy(float) > 0)
            for f in FIELDS for s in ("_d", "_h")}
    usable = np.ones(len(ov), bool)
    for f in FIELDS:            # lows that one pull lacks on every overlap row of a ticker are left out
        present = (pd.Series(good[f"{f}_d"]).groupby(tick).transform("any")
                   & pd.Series(good[f"{f}_h"]).groupby(tick).transform("any")).to_numpy(bool)
        if f in ("close", "adj_close"):
            present = np.ones(len(ov), bool)    # closes are never optional
        usable &= ~present | (good[f"{f}_d"] & good[f"{f}_h"])
    sub = ov[usable]
    low_ok = (good["low_d"] & good["low_h"])[usable]

    def day(g, i):
        return str(pd.Timestamp(g["date"].iloc[int(i)]).date())

    def note(rec):
        if notes is not None:
            notes.append(rec)

    k_raw, k_adj = {}, {}
    for t, g in sub.groupby("ticker"):
        lows = low_ok[sub.index.get_indexer(g.index)]
        # the split factor: the raw-close ratio most rows agree with; lows must sit on it too
        qc = (g["close_h"] / g["close_d"]).to_numpy(float)
        k, share = common_ratio(qc, tol)
        off_c = np.abs(qc / k - 1) > tol
        k = float(np.median(qc[~off_c]))
        ql = (g["low_h"] / g["low_d"]).to_numpy(float)
        off_l = lows & (np.abs(ql / k - 1) > tol)
        for name, off, n in (("raw closes", off_c, len(qc)), ("raw lows", off_l, int(lows.sum()))):
            if n and off.sum() * 2 > n:
                q = qc if name == "raw closes" else ql
                i = int(np.argmax(np.where(off, np.abs(q / k - 1), -1)))
                raise ValueError(f"{name} differ between pulls by more than a per-ticker constant on "
                                 f"{int(off.sum())} of {n} overlap rows (max rel. spread "
                                 f"{float(np.max(np.abs(q[off] / k - 1))):.2e}, at {t} {day(g, i)})")
        k_raw[t] = k
        for field, off in (("close", off_c), ("low", off_l)):
            for i in np.flatnonzero(off):
                note({"ticker": str(t), "field": field, "corrected_bar_at": day(g, i),
                      "why": "the pulls disagree on this bar only; the split factor is the other rows'"})
        # the dividend factor: the junction's constant; corrected prints and earlier runs are listed
        qa = (g["adj_close_h"] / g["adj_close_d"]).to_numpy(float)
        lab = ratio_runs(qa, tol)
        runs = sorted(set(lab[lab >= 0].tolist()))
        last = qa[lab == runs[-1]]
        k_adj[t] = float(np.median(last))
        if float(np.max(np.abs(last / k_adj[t] - 1))) > tol:
            i = int(np.flatnonzero(lab == runs[-1])[int(np.argmax(np.abs(last / k_adj[t] - 1)))])
            raise ValueError(f"adjusted closes differ between pulls by more than a per-ticker constant at the "
                             f"junction (max rel. spread {float(np.max(np.abs(last / k_adj[t] - 1))):.2e} over the "
                             f"rows after the last step, at {t} {day(g, i)})")
        for i in np.flatnonzero(lab < 0):
            note({"ticker": str(t), "field": "adjusted close", "corrected_bar_at": day(g, i),
                  "why": "a bar one pull corrected (it differs from both neighbours); left out"})
        for a_run, b_run in zip(runs[:-1], runs[1:]):
            j = int(np.flatnonzero(lab == b_run)[0])
            note({"ticker": str(t), "adjusted_ratio_step_at": day(g, j),
                  "before": float(np.median(qa[lab == a_run])), "after": float(np.median(qa[lab == b_run])),
                  "why": ("the pulls' dividend records or prices differ before this date; the junction's "
                          "constant is used")})
    k_raw = pd.Series(k_raw, dtype=float)
    k_adj = pd.Series(k_adj, dtype=float)
    # tickers with rows on both sides of the overlap must have at least two usable overlap rows
    lo, hi = ov["date"].min(), ov["date"].max()
    before = set(dev.loc[pd.to_datetime(dev["date"]) < lo, "ticker"])
    after = set(hold.loc[pd.to_datetime(hold["date"]) > hi, "ticker"])
    n_use = sub.groupby("ticker").size()
    aligned = set(n_use[n_use >= 2].index)
    unaligned = sorted((before & after) - aligned)
    if unaligned:
        raise ValueError(f"fewer than two usable overlap rows to align {unaligned}; refusing to mix price bases")
    dev = dev.copy()
    kr = dev["ticker"].map(k_raw).fillna(1.0)
    dev["close"] = dev["close"] * kr
    dev["low"] = dev["low"] * kr
    dev["adj_close"] = dev["adj_close"] * dev["ticker"].map(k_adj).fillna(1.0)
    return dev


def load_v3_estimation_panel() -> Panel:
    """2023-01-03 .. 2026-11-23: everything v3 may be estimated on.

    The 2026 part was opened by v2's single holdout run (it requires v2's
    committed frozen spec to read) and is now estimation data, never
    selection data (docs/V3.md).
    """
    from .frozen import committed_spec_hash

    panel = load_holdout_panel(committed_spec_hash()).slice(end=V3_ESTIMATION_END)
    if panel.dates.max() != V3_ESTIMATION_END:
        raise ValueError(f"estimation panel ends {panel.dates.max().date()}, expected {V3_ESTIMATION_END.date()}")
    return panel


def load_prospective_panel(frozen_v3_sha256: str) -> Panel:
    """Full panel through the first PROSPECTIVE_SESSIONS sessions after 2026-11-23.

    Requires the committed, unmodified config/frozen_v3.json with the presented
    hash, and refuses to return anything until that many sessions exist: the
    pre-registered design is a single read at a fixed sample size.
    """
    from .frozen import FROZEN_V3_PATH, committed_spec_hash

    if frozen_v3_sha256 != committed_spec_hash(FROZEN_V3_PATH):
        raise HoldoutLocked("frozen v3 spec hash mismatch; prospective sample stays locked")
    base = load_v3_estimation_panel()
    dev = pd.read_parquet(RAW / "dev.parquet")
    hold = pd.read_parquet(RAW / "holdout.parquet")
    pro = pd.read_parquet(RAW / "prospective.parquet")
    # dev and holdout share one basis (aligned as in v2); the prospective pull,
    # made much later, overlaps November 2026 and sets the basis for all of it
    dev = align_adjustment_basis(dev[pd.to_datetime(dev["date"]) <= DEV_END], hold)
    hold = hold[(pd.to_datetime(hold["date"]) >= HOLDOUT_START)
                & (pd.to_datetime(hold["date"]) <= V3_ESTIMATION_END)]
    past = align_adjustment_basis(pd.concat([dev, hold], ignore_index=True), pro)
    new = pro[pd.to_datetime(pro["date"]) >= PROSPECTIVE_START]
    # count only dates on which some name has a usable bar, as to_panel keeps them
    ok = np.all([np.isfinite(new[f].to_numpy(float)) & (new[f].to_numpy(float) > 0) for f in FIELDS], axis=0)
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime(new.loc[ok, "date"]).unique()))
    if len(sessions) < PROSPECTIVE_SESSIONS:
        raise HoldoutLocked(f"only {len(sessions)} prospective sessions; the pre-registered read needs "
                            f"{PROSPECTIVE_SESSIONS}")
    new = new[pd.to_datetime(new["date"]) <= sessions[PROSPECTIVE_SESSIONS - 1]]
    panel = to_panel(pd.concat([past, new], ignore_index=True))
    if not panel.dates[panel.dates <= V3_ESTIMATION_END].equals(base.dates):
        raise ValueError("prospective panel's history does not match the v3 estimation calendar")
    return panel


def _frozen_history() -> pd.DataFrame:
    """Yahoo dev + holdout bars through 2026-11-23, on the holdout pull's basis."""
    from .frozen import committed_spec_hash

    committed_spec_hash()   # v2's spec gates the 2026 file, as everywhere else
    dev = pd.read_parquet(RAW / "dev.parquet")
    hold = pd.read_parquet(RAW / "holdout.parquet")
    dev = align_adjustment_basis(dev[pd.to_datetime(dev["date"]) <= DEV_END], hold)
    hold = hold[(pd.to_datetime(hold["date"]) >= HOLDOUT_START)
                & (pd.to_datetime(hold["date"]) <= V3_ESTIMATION_END)]
    return pd.concat([dev, hold], ignore_index=True)


def load_live_panel(source: str = "yahoo", live_path=None) -> Panel:
    """History through 2026-11-23 plus newer bars (see live_panel)."""
    return live_panel(source, live_path)[0]


def live_panel(source: str = "yahoo", live_path=None, closed=None) -> tuple[Panel, dict]:
    """History through 2026-11-23 plus newer bars, with a data report.

    For model 1 this is live monitoring: the frozen v3 spec on sessions after
    the freeze. It is not model 1's prospective test, which reads its own
    pull (load_prospective_panel); it computes no pre-registered statistic of
    model 1's and cannot alter the hash-locked spec. For model 2 these bars
    are the model-1 panel of the live monitors and of the prospective read
    (research/trading/PROSPECTIVE.md), so they are a hashed input of that read.
    ``closed``: the read's declared closures, on which the archive serves no bar.

    source="yahoo": newer bars from data/raw/live.parquet. The earlier pulls
    are put on its price basis through their November 2026 overlap.
    source="robinhood": completed sessions from the Robinhood connector's
    daily bars in data/raw/robinhood/*.json (fetched by the agent, since only
    it can call the connector). They are scaled onto the frozen history and
    also fill frozen-history bars the Yahoo pull is missing or broken on
    (stitch_robinhood). A session still in progress is not in Robinhood's
    daily bars; if data/raw/live.parquet has a newer, partial Yahoo bar it is
    appended as a provisional reading, scaled the same way.
    """
    past = _frozen_history()
    if source == "yahoo":
        live = pd.read_parquet(live_path or (RAW / "live.parquet"))
        report = {"source": "yahoo"}
        if live_path is None:   # the live cache, not a frozen copy: restore purged names (archive.py)
            from . import archive
            live, arch = archive.merge(live, "live", closed=closed)
            report["from_archive"] = arch["from_archive"]
            if arch.get("archive_only_sessions"):      # dates no name in the pull has a bar on
                report["archive_only_sessions"] = arch["archive_only_sessions"]
        notes: list = []
        past = align_adjustment_basis(past, live, notes=notes)
        if notes:
            report["alignment_notes"] = notes
        new = live[pd.to_datetime(live["date"]) > V3_ESTIMATION_END]
        return to_panel(pd.concat([past, new], ignore_index=True)), report
    if source != "robinhood":
        raise ValueError(f"unknown source {source!r}")
    rh = robinhood_long(sorted((RAW / "robinhood").glob("*.json")))
    merged, report = stitch_robinhood(past, rh)
    report["source"] = "robinhood"
    last_rh = pd.to_datetime(rh["date"]).max()
    report["last_robinhood_session"] = str(last_rh.date())
    live_path = RAW / "live.parquet"
    if live_path.exists():
        live = pd.read_parquet(live_path)
        dates = pd.to_datetime(live["date"])
        partial = live[dates > last_rh]
        if len(partial):
            merged, prov = stitch_robinhood(merged, live[dates <= last_rh], fill_history=False,
                                            start_after=last_rh, extra=partial)
            report["provisional_session"] = str(pd.to_datetime(partial["date"]).max().date())
            report["provisional_max_close_spread_vs_robinhood"] = prov["max_close_spread"]
    return to_panel(merged), report


def robinhood_long(paths) -> pd.DataFrame:
    """Daily bars saved from the Robinhood connector (adjustment_type="all") as long rows.

    The bars are fully split- and dividend-adjusted, so close and low share one
    basis: adj_close = close = close_price and low = low_price. Gap-fill
    (interpolated) bars are dropped. If several files hold the same
    (ticker, date), the last file wins.
    """
    rows = []
    for path in paths:
        doc = json.loads(Path(path).read_text())
        for res in doc["data"]["results"]:
            for b in res.get("bars", []):
                if b.get("interpolated"):
                    continue
                c, lo = float(b["close_price"]), float(b["low_price"])
                rows.append((pd.Timestamp(b["begins_at"][:10]), res["symbol"], c, c, lo))
    df = pd.DataFrame(rows, columns=["date", "ticker", "adj_close", "close", "low"])
    return df.drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)


def stitch_robinhood(past: pd.DataFrame, rh: pd.DataFrame, tol: float = 2e-3,
                     fill_history: bool = True, start_after=V3_ESTIMATION_END,
                     extra: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Scale another vendor's bars onto ``past``'s basis and merge them.

    Per ticker: c = median(past adj_close / other close) over the overlap
    dates, which must agree with c within ``tol`` on every overlap date
    (vendors print the same exchange closes; an adjustment difference is a
    constant). The other vendor's rows are scaled by c on close, adjusted close
    and low, so close and low stay on one basis. They are used:
    - for every date after ``start_after``;
    - with fill_history, also for earlier dates where ``past`` has no usable
      bar (missing, or not all fields positive and finite).
    ``extra`` rows, which are not part of the overlap, are scaled with the same
    c and appended.
    Raises if a ticker that needs the other vendor's rows has no overlap.
    """
    past = past.copy()
    past["date"] = pd.to_datetime(past["date"])
    rh = rh.copy()
    rh["date"] = pd.to_datetime(rh["date"])
    good = np.all([np.isfinite(past[f]) & (past[f] > 0) for f in FIELDS], axis=0)
    ov = past[good].merge(rh, on=["date", "ticker"], suffixes=("_p", "_o"))
    ratio = ov["adj_close_p"] / ov["adj_close_o"]
    c = ratio.groupby(ov["ticker"]).median()
    spread = (ratio / ov["ticker"].map(c) - 1).abs()
    worst = spread.groupby(ov["ticker"]).max()
    if (worst > tol).any():
        bad = worst[worst > tol].round(4).to_dict()
        raise ValueError(f"closes differ between vendors by more than a constant: {bad}")
    adj_low_p = ov["low_p"] * ov["adj_close_p"] / ov["close_p"]
    low_gap = (adj_low_p / (ov["low_o"] * ov["ticker"].map(c)) - 1).abs()
    use = rh["date"] > pd.Timestamp(start_after)
    if fill_history:
        have = set(zip(past.loc[good, "ticker"], past.loc[good, "date"]))
        use |= ~pd.Series([(t, d) in have for t, d in zip(rh["ticker"], rh["date"])], index=rh.index)
    take = rh[use]
    if extra is not None:
        e = extra.copy()
        e["date"] = pd.to_datetime(e["date"])
        take = pd.concat([take, e], ignore_index=True)
    missing = sorted(set(take["ticker"]) - set(c.index))
    if missing:
        raise ValueError(f"no overlap to scale {missing}; refusing to mix price bases")
    k = take["ticker"].map(c)
    take = take.assign(adj_close=take["adj_close"] * k, close=take["adj_close"] * k,
                       low=take["low"] * take["adj_close"] / take["close"] * k)
    filled = take[take["date"] <= pd.Timestamp(start_after)]
    keep = ~pd.Series(list(zip(past["ticker"], past["date"]))).isin(
        set(zip(take["ticker"], take["date"]))).to_numpy()
    merged = pd.concat([past[keep], take[past.columns]], ignore_index=True)
    report = {"tickers_scaled": int(len(c)), "overlap_rows": int(len(ov)),
              "max_close_spread": float(worst.max()) if len(worst) else None,
              "median_low_gap": float(low_gap.median()) if len(low_gap) else None,
              "max_low_gap": float(low_gap.max()) if len(low_gap) else None,
              "history_bars_filled": sorted(f"{t} {d.date()}" for t, d in zip(filled["ticker"], filled["date"])),
              "new_sessions": sorted({str(d.date()) for d in take["date"] if d > pd.Timestamp(start_after)})}
    return merged, report
