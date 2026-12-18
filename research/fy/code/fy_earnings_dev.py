"""DEV earnings dates of the single-stock underlyings for the fy model's earnings layer (LIVE_LETF.md 6.5).

Research only: nothing here places, routes, reviews or approves an order. No option data.

Source: Yahoo's earnings calendar through yfinance `Ticker.get_earnings_dates(limit=100, offset=...)` (report date and
time stamp of each quarterly report). The page also carries EPS estimates and actuals and every report after 2018; all
of that is dropped IN MEMORY before anything is used or written: the outputs hold report dates on or before
2018-12-31 and their time stamps only (LIVE_LETF 6.5, decision 6; hygiene rule (1)/(2)).

Outputs
  research/fy/results/fy_earnings_dev.csv   symbol, report_date, stamp_et (HH:MM, New York), timing (am, pm, unknown)
  research/fy/results/fy_earnings_dev.json  the rule, per-name counts by year 2002-2018, masked name-years, failures,
                                            the CSV's sha256
  research/fy/results/live_state_reads.jsonl one design-time line recording that the Yahoo page (which holds post-2018
                                            rows) was read and what was kept (H9)

Timing rule (LIVE_LETF 6.5): a stamp before 09:30 ET is `am` (reaction on the report session), at or after 16:00 ET
`pm` (reaction on the next session), anything else `unknown` (both sessions are candidates). Declared detail: Yahoo
writes "12 AM" where it has no time of day; a midnight stamp is therefore `unknown`, not `am`.

Masked name-years (LIVE_LETF 6.5): a single-stock name-year in 2002-2018 with fewer dated reports than its traded
quarters in that year (4 for a full year; the quarters from the first trading date for the listing year) is masked:
out of the likelihood, the pools and the earnings fit (fy_fit reads the list from the JSON).

Run outside model 1's Yahoo windows (H6: 06:00-07:20 and 16:40-17:50 New York; letf_data.YAHOO_BLACKOUT too):
    /home/user/.venv-edge/bin/python -I research/fy/code/fy_earnings_dev.py [--names NVDA,INTC]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RESULTS = ROOT / "research" / "fy" / "results"
OUT_CSV = RESULTS / "fy_earnings_dev.csv"
OUT_JSON = RESULTS / "fy_earnings_dev.json"
READS_LOG = RESULTS / "live_state_reads.jsonl"
COSTS_CSV = RESULTS / "letf_costs.csv"
SYNTH_INDEX = RESULTS / "letf_synth_index.csv"

NY = "America/New_York"
DEV_FIRST, DEV_LAST = pd.Timestamp("2002-01-02"), pd.Timestamp("2018-12-31")
YEARS = list(range(2002, 2019))
H6_WINDOWS = (("06:00", "07:20"), ("16:40", "17:50"))       # LIVE_LETF H6 (model 1's windows, widened)
CSV_COLS = ["symbol", "report_date", "stamp_et", "timing"]
DEDUP_DAYS = 5                                              # two rows this close are one report (keep the later)
LEAD = DEV_FIRST - pd.Timedelta(days=120)                   # kept before 2002 so a January 2002 reaction is known


def blackout_windows() -> tuple:
    try:
        import letf_data
        extra = tuple(letf_data.YAHOO_BLACKOUT)
    except Exception:                                       # pragma: no cover - letf_data is part of the repo
        extra = ()
    return tuple(sorted(set(H6_WINDOWS) | set(extra)))


def in_blackout(now: pd.Timestamp | None = None) -> bool:
    now = pd.Timestamp.now(tz=NY) if now is None else pd.Timestamp(now).tz_convert(NY)
    hm = now.strftime("%H:%M")
    return any(a <= hm < b for a, b in blackout_windows())


def classify(stamp: pd.Timestamp) -> str:
    """am / pm / unknown from a New York time stamp (hour precision on Yahoo's page; midnight = no time given)."""
    h, m = stamp.hour, stamp.minute
    if h == 0 and m == 0:
        return "unknown"
    if (h, m) < (9, 30):
        return "am"
    if h >= 16:
        return "pm"
    return "unknown"


def dev_names() -> list[str]:
    """c_single underlyings of letf_costs.csv whose synthetic series starts on or before 2018-12-31."""
    c = pd.read_csv(COSTS_CSV)
    s = pd.read_csv(SYNTH_INDEX)
    first = s.groupby("underlying")["first"].min()
    names = sorted(c.loc[c["group"] == "c_single", "underlying"].unique())
    return [n for n in names if n in first.index and pd.Timestamp(first[n]) <= DEV_LAST]


def first_dates() -> dict:
    s = pd.read_csv(SYNTH_INDEX)
    return {k: str(v) for k, v in s.groupby("underlying")["first"].min().items()}


def rows_from_frame(sym: str, df: pd.DataFrame | None) -> list[dict]:
    """DEV rows (2002-01-02 .. 2018-12-31) of one name; EPS columns are never read."""
    if df is None or not len(df):
        return []
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(NY)
    idx = idx.tz_convert(NY)
    out = []
    for t in idx:
        day = pd.Timestamp(t.date())
        if day < LEAD or day > DEV_LAST:
            continue                                        # post-2018 rows are dropped here, unread
        out.append({"symbol": sym, "report_date": f"{day:%Y-%m-%d}", "stamp_et": f"{t:%H:%M}", "timing": classify(t)})
    return out


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """One row per report: identical dates collapse; dates within DEDUP_DAYS keep the later row."""
    if not rows:
        return [], 0
    df = pd.DataFrame(rows).drop_duplicates(["symbol", "report_date"], keep="first")
    df = df.sort_values(["symbol", "report_date"]).reset_index(drop=True)
    keep = np.ones(len(df), bool)
    d = pd.to_datetime(df["report_date"]).to_numpy()
    for i in range(len(df) - 1):
        if df["symbol"].iat[i] == df["symbol"].iat[i + 1] and (d[i + 1] - d[i]) <= np.timedelta64(DEDUP_DAYS, "D"):
            keep[i] = False
    out = df[keep].to_dict("records")
    return out, len(rows) - len(out)


def traded_quarters(year: int, first: pd.Timestamp) -> int:
    """Calendar quarters of `year` in which the name traded (from its first date; every name trades to 2018-12-31)."""
    n = 0
    for q in range(4):
        q_end = pd.Timestamp(year, 3 * q + 3, 1) + pd.offsets.MonthEnd(0)
        if first <= q_end:
            n += 1
    return n


def masked_years(rows: list[dict], sym: str, first: str | None) -> tuple[list[int], dict]:
    f = pd.Timestamp(first) if first else DEV_FIRST
    counts = {y: 0 for y in YEARS}
    for r in rows:
        y = int(r["report_date"][:4])
        if y in counts and pd.Timestamp(r["report_date"]) >= DEV_FIRST:
            counts[y] += 1
    masked = []
    for y in YEARS:
        if pd.Timestamp(y, 12, 31) < f:
            continue                                        # not listed yet: no name-year
        need = traded_quarters(y, f)
        if need and counts[y] < min(4, need):
            masked.append(y)
    return masked, counts


def fetch(sym: str, tries: int = 3, pause: float = 4.0) -> tuple[list[dict], dict]:
    """Up to two pages (offset 0 and 100) of Yahoo's earnings calendar for one name; DEV rows only."""
    import yfinance as yf
    info = {"pages": 0, "status": "ok", "error": ""}
    rows: list[dict] = []
    for offset in (0, 100):
        df, err = None, ""
        for k in range(tries):
            if in_blackout():
                raise RuntimeError("inside a Yahoo no-go window: stopped (not failed)")
            try:
                df = yf.Ticker(sym).get_earnings_dates(limit=100, offset=offset)
                err = ""
                break
            except Exception as ex:                         # network or parse error: retry
                err = f"{type(ex).__name__}: {str(ex)[:120]}"
                time.sleep(pause * (k + 1))
        if err:
            info.update(status="failed" if offset == 0 else "partial", error=err)
            break
        info["pages"] += 1
        got = rows_from_frame(sym, df)
        rows += got
        n_all = 0 if df is None else len(df)
        if df is None or n_all < 100:
            break
        idx = pd.DatetimeIndex(df.index)
        earliest = pd.Timestamp(min(idx).date())
        if earliest <= DEV_FIRST - pd.Timedelta(days=1):
            break                                           # the first page reaches back before 2002
        time.sleep(1.0)
    return rows, info


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _append_read_log(rec: dict) -> None:
    import fcntl
    READS_LOG.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(READS_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, (json.dumps(rec, sort_keys=True) + "\n").encode())
        os.fsync(fd)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def build(names: list[str], pause: float = 1.2) -> dict:
    import yfinance as yf
    started = dt.datetime.now(dt.timezone.utc)
    fd = first_dates()
    all_rows: list[dict] = []
    per: dict = {}
    for i, sym in enumerate(names):
        rows, info = fetch(sym)
        rows, n_dup = dedupe(rows)
        masked, counts = masked_years(rows, sym, fd.get(sym))
        tim = pd.Series([r["timing"] for r in rows if r["report_date"] >= "2002-01-02"]).value_counts().to_dict()
        per[sym] = {"status": info["status"], "pages": info["pages"], "error": info["error"],
                    "first_series_date": fd.get(sym), "n_dev_reports": int(sum(counts.values())),
                    "first_report": min((r["report_date"] for r in rows), default=None),
                    "last_report": max((r["report_date"] for r in rows), default=None),
                    "duplicates_dropped": n_dup, "timing": {k: int(v) for k, v in tim.items()},
                    "counts_by_year": {str(y): int(c) for y, c in counts.items()}, "masked_years": masked}
        all_rows += rows
        print(f"{i + 1}/{len(names)} {sym}: {info['status']} pages {info['pages']} dev reports "
              f"{per[sym]['n_dev_reports']} masked {len(masked)}", flush=True)
        time.sleep(pause)
    df = pd.DataFrame(all_rows, columns=CSV_COLS).sort_values(["symbol", "report_date"]).reset_index(drop=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    data = buf.getvalue().encode()
    _atomic(OUT_CSV, data)
    sha = hashlib.sha256(data).hexdigest()
    masked_all = {s: v["masked_years"] for s, v in per.items() if v["masked_years"]}
    tim_all = df.loc[df["report_date"] >= "2002-01-02", "timing"].value_counts().to_dict()
    doc = {"spec": "letf-live-1.0 section 6.5", "written_utc": dt.datetime.now(dt.timezone.utc).strftime(
               "%Y-%m-%dT%H:%M:%SZ"), "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "source": "Yahoo earnings calendar via yfinance Ticker.get_earnings_dates(limit=100, offset 0 then 100 "
                     "when the first page does not reach 2002)", "yfinance": getattr(yf, "__version__", "?"),
           "kept": f"report dates {LEAD:%Y-%m-%d}..2018-12-31 (a 120-day lead so a January 2002 reaction is known) "
                   "and their New York time stamps; every later row and every EPS field dropped in memory",
           "timing_rule": "stamp < 09:30 ET am; >= 16:00 ET pm; else unknown; a 00:00 stamp (Yahoo's no-time "
                          "placeholder) unknown", "dedupe": f"dates within {DEDUP_DAYS} days keep the later row",
           "mask_rule": "name-year 2002-2018 with fewer dated reports than min(4, traded quarters of that year) is "
                        "masked (out of likelihood, pools and the earnings fit)",
           "names": names, "n_names": len(names), "n_rows": int(len(df)),
           "n_dev_rows": int((df["report_date"] >= "2002-01-02").sum()),
           "timing_counts": {k: int(v) for k, v in tim_all.items()},
           "failed": sorted(s for s, v in per.items() if v["status"] != "ok"),
           "masked_name_years": masked_all, "n_masked_name_years": int(sum(len(v) for v in masked_all.values())),
           "csv": str(OUT_CSV.relative_to(ROOT)), "csv_sha256": sha, "per_name": per}
    _atomic(OUT_JSON, (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode())
    _append_read_log({"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "reader": "fy_earnings_dev (part A, design-time)",
                      "file": "Yahoo earnings calendar pages via yfinance get_earnings_dates",
                      "first_date": f"{LEAD:%Y-%m-%d}", "last_date": "2018-12-31",
                      "names": len(names), "purpose": "DEV report dates and time stamps for the earnings layer; the "
                      "pages also hold rows after 2018 and EPS fields, dropped in memory before any use or write"})
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names", default="", help="comma-separated subset (default: every c_single name with DEV data)")
    ap.add_argument("--pause", type=float, default=1.2)
    a = ap.parse_args(argv)
    if in_blackout():
        print(json.dumps({"status": "stopped", "reason": "inside a Yahoo no-go window"}))
        return 10
    names = [s.strip() for s in a.names.split(",") if s.strip()] or dev_names()
    doc = build(names, pause=a.pause)
    print(json.dumps({"status": "ok", "n_names": doc["n_names"], "n_dev_rows": doc["n_dev_rows"],
                      "failed": doc["failed"], "n_masked_name_years": doc["n_masked_name_years"],
                      "timing_counts": doc["timing_counts"], "csv_sha256": doc["csv_sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
