"""The outcome read and store (LIVE_LETF section 10). Imported only by fyl_score.

Reads only fund bars dated from a due row's entry session through its last possible exit, and only dates after
2026-11-27: the latest am run whose Robinhood historicals saves on both bases ("split" and "all", LIVE_LETF.md 21 A1,
P8) span the row, else Yahoo's rows in data/raw/letf/bars/<F>.parquet. Every read call appends one line to
research/fy/results/live_resolution_reads.jsonl (reader fyl_resolve, purpose resolve) before the data are used.
Writes per-row categories to data/raw/letf/live/outcomes/outcomes.parquet: no price, no return, no level is stored.

Settled bars (10.2): a Robinhood bar counts when the same calls hold a later real bar of the symbol; when a final
session has two final sessions after it and the calls have no bar for it, Yahoo's bar counts. Where both sources have
a session and they disagree about a barrier (highs straddle the limit or closes straddle the stop), Robinhood's bar is
used and the row is flagged bar_conflict.

Price basis (A1, P8, as amended after the review, P8-1; supersedes 10.3's "all" basis): the fund's NAV total return
from its actual close of the entry session, the event of the forecasts (6.7, decision 12). Robinhood: the "split" bars
(raw prices), and D_k, the step at ex-date k of split - all (Robinhood's "all" bars apply distributions additively, so
they are never used alone); Yahoo: its bars and dividend column, with Robinhood's distributions (as a share of the
previous close) on the sessions Robinhood's bars cover (Yahoo's column lacked HIBL's). A price X of session s has the
level level_{s-1}(close) x (X + D_s) / P_{s-1}, D_s = 0 off ex-dates (fyl_basis.tr_affine): an ex-date on the entry
session is not applied, one inside the hold adds D back to that session's open, high, low and close and is reinvested
at its close. A window that starts on Robinhood and needs Yahoo later is chained on Robinhood's level (src rh+yahoo); a
row whose entry close is Yahoo's (Robinhood holds no real bar of T) stays on Yahoo.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import fyl_basis as B
import fyl_common as C
from letf_data import BAR_COLS                     # 12.4: constants only, never a loader

HO_END = C.cfg()["hygiene"]["ho_end"]
STORE_COLUMNS = ["forecast_id", "category", "exit_k", "exit_session", "src", "flags", "void_reason", "resolved_utc"]
VOID_AFTER = int(C.cfg()["score"]["void_after_sessions"])
_ = BAR_COLS


class Refused(ValueError):
    pass


# --------------------------------------------------------------------------- the store

def store_path(ctx: C.Ctx) -> Path:
    return ctx.outcomes_dir / "outcomes.parquet"


def load_store(ctx: C.Ctx) -> pd.DataFrame:
    p = store_path(ctx)
    if not p.exists():
        return pd.DataFrame(columns=STORE_COLUMNS)
    return pd.read_parquet(p)


def _write_store(ctx: C.Ctx, df: pd.DataFrame) -> None:
    import io
    buf = io.BytesIO()
    df[STORE_COLUMNS].to_parquet(buf, index=False)
    C.atomic_write_bytes(store_path(ctx), buf.getvalue())


def append_outcomes(ctx: C.Ctx, rows: list[dict]) -> int:
    """Closed store: an outcome is written once; an id already present is never rewritten."""
    if not rows:
        return 0
    old = load_store(ctx)
    have = set(old["forecast_id"]) if len(old) else set()
    new = [r for r in rows if r["forecast_id"] not in have]
    if not new:
        return 0
    df = pd.concat([old, pd.DataFrame(new, columns=STORE_COLUMNS)], ignore_index=True) if len(old) else \
        pd.DataFrame(new, columns=STORE_COLUMNS)
    df["exit_k"] = pd.to_numeric(df["exit_k"], errors="coerce").astype("Int64")
    for c in ("forecast_id", "category", "exit_session", "src", "flags", "void_reason", "resolved_utc"):
        df[c] = df[c].fillna("").astype(str)
    _write_store(ctx, df)
    return len(new)


# --------------------------------------------------------------------------- the read log

class Log:
    def __init__(self, ctx: C.Ctx, run_id: str):
        self.ctx, self.run_id = ctx, run_id
        self.code_sha = C.git_blob_sha(Path(__file__))[:8]

    def line(self, files: list) -> int:
        return C.append_jsonl(self.ctx.resolution_log, {"utc": C.iso(self.ctx.now()), "run_id": self.run_id,
                                                        "reader": "fyl_resolve", "code_sha": self.code_sha,
                                                        "purpose": "resolve", "cap_sessions": None, "files": files})


def _sha8(p: Path) -> str:
    return C.sha256_file(p)[:8]


def _load_doc(p: Path) -> dict:
    raw = p.read_bytes()
    if p.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)


# --------------------------------------------------------------------------- due rows

def needed_sessions(T: str, hold_eff: int) -> list[str]:
    """T, then sessions 1..hold_eff after it."""
    return C.sessions_from(T, int(hold_eff) + 1)


def is_due(row: dict, now) -> bool:
    """A row is due once its entry session is final (its session 1 may then be read)."""
    return C.final(row["entry_session"], now)


def check_rows(rows: pd.DataFrame, now) -> None:
    for r in rows.to_dict("records"):
        if str(r["entry_session"]) <= HO_END:
            raise Refused(f"refused: {r['forecast_id']} has an entry on or before {HO_END}")
        if not is_due(r, now):
            raise Refused(f"refused: {r['forecast_id']} is not due")


# --------------------------------------------------------------------------- bars

def _is_hist_save(p: Path) -> bool:
    k = p.name.split("_")[0]
    return (len(k) > 1 and k[0] in "HS" and k[1:].isdigit() and "get_equity_historicals" in p.name
            and p.name.endswith((".json", ".json.gz")))


def _rh_runs(ctx: C.Ctx) -> list[list[Path]]:
    """The historicals saves of every am run (H: "all", S: "split"), newest run first."""
    root = ctx.rh_dir
    if not root.exists():
        return []
    runs = []
    for tdir in root.iterdir():
        if not tdir.is_dir():
            continue
        for rdir in tdir.iterdir():
            if not rdir.is_dir() or "_am" not in rdir.name:
                continue
            ps = sorted(p for p in rdir.iterdir() if _is_hist_save(p))
            if ps:
                runs.append(((tdir.name, rdir.name), ps))
    return [ps for _, ps in sorted(runs, key=lambda x: x[0], reverse=True)]


def _rh_saves(ctx: C.Ctx) -> list[Path]:
    """Every am historicals save, newest run first."""
    return [p for ps in _rh_runs(ctx) for p in ps]


def _payload(doc: dict) -> dict:
    """The tool's data object of a save ({"data": <the result>} where the result is {"data": {...}, "guide"})."""
    d = doc.get("data") or {}
    if isinstance(d, dict) and isinstance(d.get("data"), dict):
        d = d["data"]
    return d if isinstance(d, dict) else {}


def _rh_bars(doc: dict) -> dict[str, pd.DataFrame]:
    """symbol -> real day bars of a saved am historicals call. A symbol the validator marks "symbol unused"
    (C.hist_symbol_problem: a non-positive price, a bar out of order or outside the call's window, a non-regular
    session) is left out whole, as in the state (review R5); its outcomes then come from Yahoo or wait."""
    out = {}
    data = _payload(doc)
    res = data.get("results")
    inp = doc.get("input") or {}
    start = str(inp.get("start_time") or "")[:10] or None
    end = str(inp.get("end_time") or "")[:10] or None
    for item in res or []:
        sym = item.get("symbol")
        bad, _good = C.hist_symbol_problem(item.get("bars") or [], start, end)
        if bad:
            continue
        rows = []
        for b in item.get("bars") or []:
            if b.get("interpolated") or (b.get("session") not in (None, "reg")):
                continue
            try:
                c = float(b["close_price"])
                rows.append({"date": str(b["begins_at"])[:10], "open": float(b["open_price"]),
                             "high": float(b["high_price"]), "low": float(b["low_price"]), "close": c})
            except (KeyError, TypeError, ValueError):
                continue
        if sym and rows:
            out[sym] = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date").reset_index(
                drop=True)
    return out


class Bars:
    """The bars of one resolve call: one log line for the Robinhood saves used, one for the Yahoo files read.

    Robinhood (A1, P8): per am run, the "all" (H) and "split" (S) saves; a symbol counts from the newest run whose two
    bases both hold it, both start on or before the window, and fit the additive shape (fyl_basis.combine); its bars
    are the split bars from the window's first session with a `dist` column (D at each ex-date). A run with only one
    basis for a symbol is skipped for it (older runs, else Yahoo after two final sessions, else the row waits): never
    the "all" bars alone. d_rh[s] = {session: D_k / P_{k-1}} of the run used, and cover_rh[s] the sessions it decides:
    Yahoo's levels take Robinhood's distributions there (Yahoo's dividend column can lack one). why[s] names the
    reason a symbol has no Robinhood basis (the newest run's state is overwritten by older runs')."""

    def __init__(self, ctx: C.Ctx, log: Log, rows: pd.DataFrame):
        self.ctx = ctx
        windows: dict[str, tuple[str, str]] = {}
        for r in rows.to_dict("records"):
            need = needed_sessions(r["entry_session"], max(int(r["hold_eff"]), 1))
            last = C.sessions_from(need[-1], VOID_AFTER + 1)[-1]
            lo, hi = windows.get(r["ticker"], (need[0], last))
            windows[r["ticker"]] = (min(lo, need[0]), max(hi, last))
        self.windows = windows
        self.rh: dict[str, pd.DataFrame] = {}
        self.rh_file: dict[str, str] = {}
        self.d_rh: dict[str, dict[str, float]] = {}            # symbol -> {session: D_k / P_{k-1}} where Robinhood
        self.cover_rh: dict[str, set[str]] = {}                # shows one; the sessions whose D Robinhood decides
        self.why: dict[str, str] = {}
        files = []
        want = set(windows)
        split_key = C.cfg()["rh"]["price_basis"]["split_adjustment"]
        for paths in _rh_runs(ctx):
            if not want:
                break
            docs = []
            for p in paths:
                doc = _load_doc(p)
                inp = doc.get("input") or {}
                docs.append((p, str(inp.get("adjustment_type") or ""), str(inp.get("start_time", ""))[:10],
                             _rh_bars(doc)))
            used: dict[Path, list[str]] = {p: [] for p, *_ in docs}
            for s in sorted(want):
                lo, hi = windows[s]
                sides, held = {}, set()
                for p, adj, start, got in docs:
                    if adj in ("all", split_key) and s in got:
                        held.add(adj)
                        if start and start <= lo:
                            sides[adj] = (p, got[s])
                if "all" not in sides or split_key not in sides:
                    absent = [k for k in (split_key, "all") if k not in held]
                    self.why[s] = f"no {' or '.join(absent)} bars" if absent else f"the saves start after {lo}"
                    continue
                cut = {k: b[(b["date"] > HO_END) & (b["date"] >= lo) & (b["date"] <= hi)]
                       for k, (_, b) in sides.items()}
                if cut[split_key].empty:
                    continue
                comb, why = B.combine({s: cut[split_key]}, {s: cut["all"]})
                if s not in comb:
                    self.why[s] = why.get(s, "no basis")
                    continue
                b = comb[s].reset_index(drop=True)
                b["date"] = b["date"].dt.strftime("%Y-%m-%d")
                self.rh[s] = b
                self.rh_file[s] = ctx.rel(sides[split_key][0])
                c, dv = b["close"].to_numpy(float), b["dist"].to_numpy(float)
                self.d_rh[s] = {b["date"].iloc[i]: float(dv[i] / c[i - 1]) for i in range(1, len(b)) if dv[i] > 0}
                self.cover_rh[s] = set(b["date"].iloc[1:])
                self.why.pop(s, None)
                for k, (p, _) in sides.items():
                    used[p].append(s)
            for p, *_ in docs:
                syms = used[p]
                if syms:
                    d = pd.concat([self.rh[s]["date"] for s in syms])
                    files.append([ctx.rel(p), d.min(), d.max(), int(sum(len(self.rh[s]) for s in syms)), _sha8(p)])
                else:
                    files.append([ctx.rel(p), None, None, 0, _sha8(p)])      # opened, not used: logged with n 0
            for s in {s for v in used.values() for s in v}:
                want.discard(s)
        log.line(files)
        self.y: dict[str, pd.DataFrame] = {}
        yfiles = []
        for s, (lo, hi) in sorted(windows.items()):
            p = ctx.bars / f"{s}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p, columns=["date", "open", "high", "low", "close", "dividend", "split"])
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[(df["date"] > HO_END) & (df["date"] >= lo) & (df["date"] <= hi)]
            if df.empty:
                yfiles.append([ctx.rel(p), None, None, 0, _sha8(p)])
                continue
            self.y[s] = df.reset_index(drop=True)
            yfiles.append([ctx.rel(p), df["date"].iloc[0], df["date"].iloc[-1], int(len(df)), _sha8(p)])
        log.line(yfiles)


# --------------------------------------------------------------------------- one row

def _final_after(s: str, now) -> int:
    """Number of final sessions strictly after session s."""
    n = 0
    for x in C.sessions_from(s, VOID_AFTER + 3)[1:]:
        if C.final(x, now):
            n += 1
        else:
            break
    return n


def resolve_row(r: dict, bars: Bars, scoring, now, react: dict | None = None) -> dict | None:
    """The outcome of one logged row, or None while it is pending."""
    fid, tk, T = r["forecast_id"], r["ticker"], str(r["entry_session"])
    hold = int(float(r["hold_eff"]))
    base = {"forecast_id": fid, "exit_k": None, "exit_session": "", "src": "", "flags": "", "void_reason": "",
            "resolved_utc": C.iso(now)}
    if hold <= 0:
        return {**base, "category": "VOID", "void_reason": "blocked"}
    need = needed_sessions(T, hold)
    rh = bars.rh.get(tk)
    y = bars.y.get(tk)
    rh_by = {d: i for i, d in enumerate(rh["date"])} if rh is not None else {}
    rh_last = rh["date"].iloc[-1] if rh is not None and len(rh) else None
    y_by = {d: i for i, d in enumerate(y["date"])} if y is not None else {}
    # which bar counts for each needed session
    src: list[str | None] = []
    for s in need:
        rh_ok = s in rh_by and rh_last is not None and s < rh_last       # settled: a later real bar in the call
        y_ok = C.final(s, now) and _final_after(s, now) >= C.livecal().FALLBACK_SESSIONS and s in y_by
        if rh_ok and (not src or src[0] == "rh"):                        # (a row whose entry close is Yahoo's
            src.append("rh")                                             # stays on Yahoo: one basis from T)
        elif y_ok:                                                       # no settled Robinhood bar after two
            src.append("yahoo")                                          # final sessions: Yahoo's bar counts
        else:
            src.append(None)
    flags = set()
    entry_src = src[0]
    if entry_src is None:
        if C.final(T, now) and _final_after(T, now) >= VOID_AFTER:
            return {**base, "category": "VOID", "void_reason": "no_entry_close"}
        return None
    d_rh = bars.d_rh.get(tk, {})
    if any(T < d <= need[-1] for d in d_rh):
        flags.add("distribution_in_window")
    if y is not None and len(y):
        win = y[(y["date"] > T) & (y["date"] <= need[-1])]
        if (pd.to_numeric(win["dividend"], errors="coerce").fillna(0) > 0).any():
            flags.add("distribution_in_window")
        sp = pd.to_numeric(win["split"], errors="coerce")
        if ((sp.fillna(1.0) != 1.0)).any():
            flags.add("split_in_window")
            if (sp.isna() | (sp <= 0)).any():
                return {**base, "category": "VOID", "void_reason": "split_without_ratio"}
    # the NAV total return (A1, P8, finding P8-1): a price X of session s has the level a_s (X + d_s)
    # (fyl_basis.tr_affine), i.e. level_{s-1}(close) x (X + D_s) / P_{s-1}; levels from the entry e divide by e's close
    lv_rh: dict[str, tuple[float, float]] = {}
    if rh is not None and len(rh):
        a, dd = B.tr_affine(rh["close"].to_numpy(float), rh["dist"].to_numpy(float))
        lv_rh = {d: (float(a[i]), float(dd[i])) for i, d in enumerate(rh["date"])}
    lv_y: dict[str, tuple[float, float]] | None = None
    if y is not None and len(y):
        c = y["close"].to_numpy(float)
        div = pd.to_numeric(y["dividend"], errors="coerce").fillna(0.0).to_numpy(float).copy()
        cover = bars.cover_rh.get(tk, set())
        for i, d in enumerate(y["date"]):
            if i and d in cover:                               # Robinhood's distributions where its bars decide,
                div[i] = d_rh.get(d, 0.0) * c[i - 1]           # as a share of the previous close
        a, dd = B.tr_affine(c, div)
        lv_y = {d: (float(a[i]), float(dd[i])) for i, d in enumerate(y["date"])}

    def lev(t: dict, s: str, x) -> float:
        return t[s][0] * (float(x) + t[s][1])

    O, H, Lo, Cl = [], [], [], []
    anchor = None                                              # (session, entry-relative level per Yahoo level)
    e_rh = None                                                # the entry close's level on Robinhood's basis
    used = set()
    for j, (s, sc) in enumerate(zip(need, src)):
        if sc is None:
            break
        if sc == "rh":
            b = rh.iloc[rh_by[s]]
            if j == 0:
                e_rh = lev(lv_rh, s, b["close"])
                anchor = (s, 1.0 / lev(lv_y, s, y.iloc[y_by[s]]["close"])) if lv_y is not None and s in y_by \
                    else None
                continue
            row = tuple(lev(lv_rh, s, b[k]) / e_rh for k in ("open", "high", "low", "close"))
            if lv_y is not None and s in y_by:
                # the latest Robinhood session Yahoo also holds: where a later Yahoo stretch is chained
                anchor = (s, row[3] / lev(lv_y, s, y.iloc[y_by[s]]["close"]))
            else:
                anchor = None
            used.add("rh")
        else:
            yb = y.iloc[y_by[s]]
            if j == 0:
                anchor = (s, 1.0 / lev(lv_y, s, yb["close"]))
                continue
            if anchor is None:
                break                                          # no common session to chain on: wait (or void)
            row = tuple(anchor[1] * lev(lv_y, s, yb[k]) for k in ("open", "high", "low", "close"))
            used.add("yahoo")
        O.append(float(row[0]))
        H.append(float(row[1]))
        Lo.append(float(row[2]))
        Cl.append(float(row[3]))
    tp = float(r["tp"]) if str(r.get("tp", "")) not in ("", "nan") else None
    st = float(r["stop"]) if str(r.get("stop", "")) not in ("", "nan") else None
    out = scoring.resolve_path(O, H, Lo, Cl, 1.0, tp, st, hold) if Cl else {"category": "PENDING"}
    if out["category"] == "PENDING":
        k = len(Cl) + 1                                        # the next needed session
        if k < len(need):
            s = need[k]
            if C.final(s, now) and _final_after(s, now) >= VOID_AFTER:
                return {**base, "category": "VOID", "void_reason": "no_bar"}
        return None
    # bar_conflict: both sources on a session up to the exit, disagreeing about a barrier (both on the NAV basis)
    if e_rh is not None and lv_y is not None and T in y_by:
        ey = lev(lv_y, T, y.iloc[y_by[T]]["close"])
        for s in need[1:out["exit_k"] + 1]:
            if s in rh_by and s in y_by:
                hr = lev(lv_rh, s, rh.iloc[rh_by[s]]["high"]) / e_rh
                cr = lev(lv_rh, s, rh.iloc[rh_by[s]]["close"]) / e_rh
                hy = lev(lv_y, s, y.iloc[y_by[s]]["high"]) / ey
                cy = lev(lv_y, s, y.iloc[y_by[s]]["close"]) / ey
                if tp is not None and (hr >= 1 + tp) != (hy >= 1 + tp):
                    flags.add("bar_conflict")
                if st is not None and (cr <= 1 - st) != (cy <= 1 - st):
                    flags.add("bar_conflict")
    if out.get("ambiguous"):
        flags.add("ambiguous")
    if out.get("tp_gap"):
        flags.add("tp_gap")
    if react and str(r.get("underlying_key")) in react:
        inside = [d for d in react[str(r["underlying_key"])] if need[1] <= d <= need[out["exit_k"]]]
        if inside and str(r.get("earn_react") or "") not in inside:
            flags.add("earn_moved")
    src_txt = "+".join(x for x in ("rh", "yahoo") if x in used | {entry_src}) or entry_src
    order = ("ambiguous", "tp_gap", "bar_conflict", "split_in_window", "distribution_in_window", "earn_moved")
    return {**base, "category": out["category"], "exit_k": int(out["exit_k"]),
            "exit_session": need[int(out["exit_k"])], "src": src_txt,
            "flags": ";".join(f for f in order if f in flags)}


def _reactions(ctx: C.Ctx, log: Log, model=None) -> dict[str, list[str]]:
    """Reaction sessions of reports in the latest am earnings saves (for earn_moved)."""
    root = ctx.rh_dir
    if not root.exists():
        return {}
    days = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)
    for d in days:
        files = sorted(p for r in d.iterdir() if r.is_dir() and "_am" in r.name for p in r.iterdir()
                       if p.name.startswith("E") and "earnings_calendar" in p.name)
        if not files:
            continue
        out: dict[str, list[str]] = {}
        rec = []
        for p in files:
            doc = _load_doc(p)
            res = _payload(doc).get("results")
            dates = []
            for x in res or []:
                rep = x.get("report") or {}
                day, timing = str(rep.get("date") or "")[:10], str(rep.get("timing") or "")
                if not day:
                    continue
                dates.append(day)
                sess = C.sessions_from(day, 2) if C.is_session(day) else C.sessions_after(day, 1)
                cand = {"am": sess[:1], "pm": sess[1:2]}.get(timing, sess[:2])
                out.setdefault(str(x.get("symbol")), []).extend(cand)
            rec.append([ctx.rel(p), min(dates) if dates else None, max(dates) if dates else None, len(dates),
                        _sha8(p)])
        log.line(rec)
        return out
    return {}


# --------------------------------------------------------------------------- resolve

def resolve(ctx: C.Ctx, rows: pd.DataFrame, now=None, run_id: str = "", notes: dict | None = None) -> list[dict]:
    """Outcomes of ``rows`` (forecast-log rows, all due); pending rows are left out. Refuses entries on or before
    2026-11-27 and rows not due. ``notes`` (a dict) receives basis_missing: {ticker: why} for funds without a
    Robinhood basis on both "split" and "all" bars (their rows wait or use Yahoo; A1 P8: never silent)."""
    now = C.utc(now if now is not None else ctx.now())
    if rows is None or not len(rows):
        return []
    check_rows(rows, now)
    log = Log(ctx, run_id)
    blocked = rows[pd.to_numeric(rows["hold_eff"], errors="coerce").fillna(0).astype(int) <= 0]
    live = rows.drop(blocked.index)
    out = [{"forecast_id": r["forecast_id"], "category": "VOID", "exit_k": None, "exit_session": "", "src": "",
            "flags": "", "void_reason": "blocked", "resolved_utc": C.iso(now)} for r in blocked.to_dict("records")]
    if len(live):
        bars = Bars(ctx, log, live)
        if notes is not None:
            notes["basis_missing"] = dict(sorted(bars.why.items()))
        react = _reactions(ctx, log) if (live["group"].astype(str).isin(["single"]).any() or
                                          live.get("earn_react", pd.Series(dtype=str)).astype(str).str.len().gt(0)
                                          .any()) else {}
        sc = ctx.get_scoring()
        for r in live.to_dict("records"):
            o = resolve_row(r, bars, sc, now, react)
            if o is not None:
                out.append(o)
    return out
