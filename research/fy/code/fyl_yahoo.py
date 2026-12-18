"""Yahoo: incremental refresh of the data set, rebasing, attic, quarantine, earnings history, pm fallback prices and
the no-go windows (section 13.6).

- No request in 06:00-07:20 or 16:40-17:50 New York time (model 1's windows): the injected clock is checked before
  every batch, and the refresh stops (not fails) inside a window; symbols not done keep their stored end
  (`yahoo_stale`).
- Incremental refresh: yf.download(batch, start=<stored last date minus 10 sessions>, auto_adjust=False,
  actions=True, group_by="ticker", threads=True, timeout=30) in batches of 40, then 8, then 1, within a 5-minute
  budget. Overlap rules: closes equal within 1e-6 and no split -> append; one common factor within 1e-4 or a split ->
  full download, returns checked equal on the common range, the old file to data/raw/letf/attic/<date>/; anything
  else -> keep the file, quarantine the new rows, flag `yahoo_revision`. A new fund gets a full download; a history
  starting after the stored end or off its inception is not merged (`ticker_reuse`). Atomic parquet replace;
  manifest.json updated. rates.parquet takes ^IRX after its stored last date; vix.parquet takes ^VIX, ^VIX3M, ^VXN.
- This module reads only its own refresh files under data/raw/letf (12.4). Nothing from Robinhood is written into
  data/raw/letf/bars.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

import fyl_common as C
from letf_data import BAR_COLS, frame_from_yahoo

Y = C.cfg()["yahoo"]


class NoGo(Exception):
    pass


def in_no_go(now) -> bool:
    t = C.ny(now).strftime("%H:%M")
    return any(a <= t < b for a, b in Y["no_go_et"])


def check_clock(ctx: C.Ctx) -> None:
    if in_no_go(ctx.now()):
        raise NoGo(f"Yahoo no-go window at {C.ny_hm(ctx.now())} New York")


def log_read(ctx: C.Ctx, run_id: str, purpose: str, cap: int, files: list) -> int | None:
    """The read log of 12.3 for this module's own reads of the data set (reader fyl_yahoo)."""
    if not files:
        return None
    return C.append_jsonl(ctx.state_log, {"utc": C.iso(ctx.now()), "run_id": run_id, "reader": "fyl_yahoo",
                                          "code_sha": C.git_blob_sha(__file__)[:8], "purpose": purpose,
                                          "cap_sessions": cap, "files": files})


def bar_file(ctx: C.Ctx, sym: str) -> Path:
    return ctx.bars / f"{sym}.parquet"


def _read(p: Path) -> pd.DataFrame | None:
    if not p.exists():
        return None
    return pd.read_parquet(p)


def _bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _tr(df: pd.DataFrame) -> pd.Series:
    c = df["close"].astype(float)
    return ((c + df["dividend"].astype(float)) / c.shift(1) - 1.0).set_axis(pd.DatetimeIndex(df["date"]))


def _sub(frame: pd.DataFrame, sym: str) -> pd.DataFrame | None:
    """The per-ticker frame out of a yf.download result (MultiIndex either way round, or a single frame)."""
    if frame is None or len(frame) == 0:
        return None
    cols = frame.columns
    if isinstance(cols, pd.MultiIndex):
        for lvl in range(cols.nlevels):
            if sym in cols.get_level_values(lvl):
                sub = frame.xs(sym, axis=1, level=lvl)
                return sub if sub.dropna(how="all").shape[0] else None
        return None
    return frame


def _start_for(stored: pd.DataFrame | None) -> str | None:
    if stored is None or stored.empty:
        return None
    last = pd.Timestamp(stored["date"].max())
    try:
        return C.sessions_before(last, Y["overlap_sessions"])[0]
    except Exception:
        return C.ds(last - pd.Timedelta(days=16))


class Refresh:
    """One refresh pass over a list of symbols. ``apply`` False (rehearsals) downloads but writes nothing."""

    def __init__(self, ctx: C.Ctx, T: str, purpose: str, inception: dict | None = None, budget_s: float | None = None,
                 run_id: str = ""):
        self.ctx, self.T, self.purpose, self.run_id = ctx, T, purpose, run_id or f"{T}_{purpose}"
        self.inception = inception or {}
        self.budget = Y["budget_s"] if budget_s is None else budget_s
        self.rep = {"purpose": purpose, "T": T, "appended": [], "rebased": [], "quarantined": [], "new": [],
                    "ticker_reuse": [], "unchanged": [], "failed": [], "stale": [], "stopped": None, "batches": 0,
                    "written": [], "applied": bool(ctx.yahoo_apply), "revision": []}
        self.t0 = time.monotonic()
        self.man_updates: dict = {}
        self.reads: list = []                       # [path, first, last, rows, sha256] for the run's manifest (A1 P9)

    def _cut(self) -> pd.Timestamp:
        """Rows dated on or after this day are never stored: the first day whose session is not final at the clock
        (C.first_unfinal_day), and for the am also T (its state is through T-1). A weekly refresh run on a session
        day (by hand) therefore never stores that session's unfinished row (review R2)."""
        cut = pd.Timestamp(C.first_unfinal_day(self.ctx.now()))
        if self.purpose != "weekly":
            cut = min(cut, pd.Timestamp(self.T))
        return cut

    # ------------------------------------------------------------------ download
    def _download(self, batch: list[str], start: str | None) -> pd.DataFrame | None:
        check_clock(self.ctx)
        self.rep["batches"] += 1
        yf = self.ctx.get_yf()
        kw = dict(auto_adjust=False, actions=True, group_by="ticker", threads=True, timeout=Y["timeout_s"],
                  progress=False)
        if start is None:
            kw["period"] = "max"
        else:
            kw["start"] = start
        return yf.download(batch if len(batch) > 1 else batch[0], **kw)

    def _over_budget(self) -> bool:
        return time.monotonic() - self.t0 > self.budget

    def run(self, symbols: list[str]) -> dict:
        if not self.ctx.yahoo:
            self.rep["stopped"] = "Yahoo disabled in this mode"
            self.rep["stale"] = list(symbols)
            return self.rep
        todo = list(dict.fromkeys(symbols))
        stored = {s: _read(bar_file(self.ctx, s)) for s in todo}
        self._log_reads(stored)
        sizes = list(Y["batches"])
        pending = [s for s in todo if stored[s] is not None]
        new = [s for s in todo if stored[s] is None]
        try:
            for n in sizes:
                if not pending:
                    break
                failed = []
                for i in range(0, len(pending), n):
                    if self._over_budget():
                        raise TimeoutError("budget")
                    batch = pending[i:i + n]
                    starts = [x for x in (_start_for(stored[s]) for s in batch) if x]
                    start = min(starts) if starts else None
                    try:
                        frame = self._download(batch, start)
                    except NoGo:
                        raise
                    except Exception:
                        failed += batch
                        continue
                    finally:
                        self.ctx.sleep(Y["pause_s"])
                    for s in batch:
                        sub = _sub(frame, s)
                        if sub is None:
                            failed.append(s)
                            continue
                        self._merge(s, stored[s], sub)
                pending = failed
            self.rep["failed"] += pending
            for s in new:
                if self._over_budget():
                    raise TimeoutError("budget")
                try:
                    frame = self._download([s], None)
                except NoGo:
                    raise
                except Exception:
                    self.rep["failed"].append(s)
                    continue
                finally:
                    self.ctx.sleep(Y["pause_s"])
                sub = _sub(frame, s)
                if sub is None:
                    self.rep["failed"].append(s)
                    continue
                self._new(s, sub)
        except NoGo as e:
            self.rep["stopped"] = str(e)
        except TimeoutError:
            self.rep["stopped"] = f"budget of {self.budget:.0f} s reached"
        done = set(self.rep["appended"] + [r["symbol"] for r in self.rep["rebased"]] + self.rep["unchanged"]
                   + self.rep["new"])
        self.rep["stale"] = [s for s in todo if s not in done]
        self._finish_manifest()
        if self.ctx.yahoo_apply:
            C.append_jsonl(self.ctx.live / "yahoo" / "refresh_log.jsonl", dict(self.rep, utc=C.iso(self.ctx.now())))
        return self.rep

    def _log_reads(self, stored: dict) -> None:
        """H9: one line in live_state_reads.jsonl for the stored rows this refresh compares (the overlap tails)."""
        files = []
        for s, df in stored.items():
            if df is None or not len(df):
                continue
            tail = df.tail(Y["overlap_sessions"] + 5)
            p = bar_file(self.ctx, s)
            files.append([self.ctx.rel(p), C.ds(tail["date"].min()), C.ds(tail["date"].max()), int(len(tail)),
                          C.sha256_file(p)])
        self.reads = files
        log_read(self.ctx, self.run_id, "yahoo_refresh", Y["overlap_sessions"] + 5, [f[:4] + [f[4][:8]] for f in files])

    # ------------------------------------------------------------------ merge rules
    def _write(self, s: str, df: pd.DataFrame) -> None:
        if not self.ctx.yahoo_apply:
            return
        p = bar_file(self.ctx, s)
        df = df[BAR_COLS].sort_values("date").reset_index(drop=True)
        C.atomic_write_bytes(p, _bytes(df))
        self.rep["written"].append(s)
        self.man_updates[f"bars/{s}.parquet"] = {"bytes": p.stat().st_size, "sha256": C.sha256_file(p),
                                                 "rows": int(len(df)), "first": C.ds(df["date"].min()),
                                                 "last": C.ds(df["date"].max())}

    def _attic(self, s: str) -> None:
        if not self.ctx.yahoo_apply:
            return
        p = bar_file(self.ctx, s)
        d = self.ctx.raw / "attic" / self.T
        d.mkdir(parents=True, exist_ok=True)
        dst = d / p.name
        if dst.exists():
            dst = d / f"{p.stem}_{C.compact(self.ctx.now())}{p.suffix}"
        C.atomic_write_bytes(dst, p.read_bytes())

    def _quarantine(self, s: str, rows: pd.DataFrame, why: str) -> None:
        self.rep["quarantined"].append({"symbol": s, "why": why, "rows": int(len(rows))})
        if not self.ctx.yahoo_apply:
            return
        q = self.ctx.live / "yahoo" / "quarantine" / f"{s}_{self.T}.parquet"
        C.atomic_write_bytes(q, _bytes(rows[BAR_COLS]))

    def _merge(self, s: str, stored: pd.DataFrame, sub: pd.DataFrame) -> None:
        new, _notes = frame_from_yahoo(sub)
        new = new[new["date"] < self._cut()]
        if new.empty:
            self.rep["unchanged"].append(s)
            return
        old = stored.copy()
        old["date"] = pd.to_datetime(old["date"]).astype("datetime64[ns]")
        last = old["date"].max()
        ov = old.merge(new, on="date", suffixes=("_o", "_n"))
        after = new[new["date"] > last]
        split_new = bool((after["split"] != 1.0).any()) or bool((ov["split_o"] != ov["split_n"]).any())
        if len(ov) == 0:
            self._rebase(s, old, "no overlap with the stored rows")
            return
        rel = (ov["close_n"] / ov["close_o"] - 1.0).abs()
        if bool((rel <= Y["close_rel_tol"]).all()) and not split_new:
            if after.empty:
                self.rep["unchanged"].append(s)
                return
            out = pd.concat([old[BAR_COLS], after[BAR_COLS]], ignore_index=True)
            self._write(s, out)
            self.rep["appended"].append(s)
            return
        ratio = ov["close_n"] / ov["close_o"]
        common = bool((ratio.max() / ratio.min() - 1.0) <= Y["factor_rel_tol"])
        if common or split_new:
            self._rebase(s, old, "split" if split_new else f"common factor {ratio.median():.6g}")
            return
        self._quarantine(s, after if len(after) else new, "overlap closes differ without one factor")
        self.rep["revision"].append(s)

    def _rebase(self, s: str, old: pd.DataFrame, why: str) -> None:
        if self._over_budget():
            raise TimeoutError("budget")
        try:
            frame = self._download([s], None)
        except NoGo:
            raise
        except Exception:
            self.rep["failed"].append(s)
            return
        finally:
            self.ctx.sleep(Y["pause_s"])
        sub = _sub(frame, s)
        if sub is None:
            self.rep["failed"].append(s)
            return
        full, _ = frame_from_yahoo(sub)
        full = full[full["date"] < self._cut()]
        if full.empty or full["date"].min() > old["date"].min() + pd.Timedelta(days=Y["inception_tol_days"]):
            self.rep["ticker_reuse"].append(s)
            return
        a, b = _tr(old), _tr(full)
        both = a.index.intersection(b.index)[1:]
        if len(both) and (np.abs(a.loc[both] - b.loc[both]) > Y["returns_tol"]).fillna(False).any():
            self._quarantine(s, full, f"rebase ({why}): returns differ on the common range")
            return
        self._attic(s)
        self._write(s, full)
        self.rep["rebased"].append({"symbol": s, "why": why})

    def _new(self, s: str, sub: pd.DataFrame) -> None:
        full, _ = frame_from_yahoo(sub)
        full = full[full["date"] < self._cut()]
        if full.empty:
            self.rep["failed"].append(s)
            return
        inc = self.inception.get(s)
        if inc and abs((full["date"].min() - pd.Timestamp(inc)).days) > Y["inception_tol_days"]:
            self.rep["ticker_reuse"].append(s)
            return
        self._write(s, full)
        self.rep["new"].append(s)

    def _finish_manifest(self) -> None:
        if not self.man_updates or not self.ctx.yahoo_apply:
            return
        mp = self.ctx.raw / "manifest.json"
        man = C.read_json(mp, {"files": {}})
        man.setdefault("files", {}).update(self.man_updates)
        man["n_files"] = len(man["files"])
        man["updated_utc"] = C.iso(self.ctx.now())
        C.atomic_write_json(mp, man)


# --------------------------------------------------------------------------- market files

def update_market(ctx: C.Ctx, T: str, run_id: str = "") -> dict:
    """Append ^VIX/^VIX3M/^VXN closes to vix.parquet and ^IRX / 100 to rates.parquet after their stored last dates
    (sessions before T). Returns {vix_last, rf_last, rf_stale}."""
    out = {}
    if not ctx.yahoo_apply:
        return {"applied": False}
    vp = ctx.raw / "vix.parquet"
    vix = _read(vp)
    files = []
    for p_ in [vp, ctx.raw / "rates.parquet"] + [bar_file(ctx, s_) for s_ in Y["market_symbols"]]:
        d_ = _read(p_)
        if d_ is not None and len(d_):
            t_ = d_.tail(10)
            files.append([ctx.rel(p_), C.ds(t_["date"].min()), C.ds(t_["date"].max()), int(len(t_)),
                          C.sha256_file(p_)])
    log_read(ctx, run_id or f"{T}_market", "yahoo_market", 10, [f[:4] + [f[4][:8]] for f in files])
    out["read_files"] = files                       # full sha256, for the run's manifest (A1 P9)
    # no row of a session that is not final at the clock (review R2), and nothing on or after T
    cut = min(pd.Timestamp(T), pd.Timestamp(C.first_unfinal_day(ctx.now())))
    if vix is not None:
        last = pd.Timestamp(vix["date"].max())
        parts = {}
        for name, sym in (("vix", "^VIX"), ("vix3m", "^VIX3M"), ("vxn", "^VXN")):
            b = _read(bar_file(ctx, sym))
            if b is None:
                continue
            b = b[(b["date"] > last) & (b["date"] < cut)].dropna(subset=["close"])
            parts[name] = pd.Series(b["close"].to_numpy(), index=pd.DatetimeIndex(b["date"]))
        if parts.get("vix") is not None and len(parts["vix"]):
            idx = parts["vix"].index
            add = pd.DataFrame({"date": idx})
            for name, sym in (("vix", "^VIX"), ("vix3m", "^VIX3M"), ("vxn", "^VXN")):
                s = parts.get(name, pd.Series(dtype=float)).reindex(idx)
                add[name] = s.to_numpy()
                add[name + "_src"] = np.where(s.notna().to_numpy(), f"yahoo:{sym}", "")
            new = pd.concat([vix, add[vix.columns]], ignore_index=True)
            new["date"] = pd.to_datetime(new["date"]).astype("datetime64[ns]")
            C.atomic_write_bytes(vp, _bytes(new))
            out["vix_appended"] = int(len(add))
        out["vix_last"] = C.ds(_read(vp)["date"].max())
    rp = ctx.raw / "rates.parquet"
    rates = _read(rp)
    if rates is not None:
        last = pd.Timestamp(rates["date"].max())
        b = _read(bar_file(ctx, "^IRX"))
        if b is not None:
            b = b[(b["date"] > last) & (b["date"] < cut)].dropna(subset=["close"])
            if len(b):
                add = pd.DataFrame({"date": pd.to_datetime(b["date"]).astype("datetime64[ns]"),
                                    "rf": b["close"].to_numpy() / 100.0, "source": "yahoo:^IRX"})
                new = pd.concat([rates, add], ignore_index=True)
                C.atomic_write_bytes(rp, _bytes(new))
                out["rf_appended"] = int(len(add))
        rl = pd.Timestamp(_read(rp)["date"].max())
        out["rf_last"] = C.ds(rl)
        try:
            out["rf_stale"] = rl < pd.Timestamp(C.sessions_before(T, Y["rf_stale_sessions"])[0])
        except Exception:
            out["rf_stale"] = False
    mp = ctx.raw / "manifest.json"
    man = C.read_json(mp, {"files": {}})
    for name in ("vix.parquet", "rates.parquet"):
        p = ctx.raw / name
        if p.exists():
            d = _read(p)["date"]
            man.setdefault("files", {})[name] = {"bytes": p.stat().st_size, "sha256": C.sha256_file(p),
                                                 "rows": int(len(d)), "first": C.ds(d.min()), "last": C.ds(d.max())}
    C.atomic_write_json(mp, man)
    return out


def refresh_am(ctx: C.Ctx, T: str, symbols: list[str], inception: dict | None = None, run_id: str = "",
               budget_s: float | None = None) -> dict:
    """The am's incremental refresh: universe funds, proxies and stocks, ^VIX, ^VIX3M, ^VXN, ^IRX."""
    syms = list(dict.fromkeys(list(symbols) + Y["market_symbols"]))
    r = Refresh(ctx, T, "am", inception, budget_s=budget_s, run_id=run_id)
    rep = r.run(syms)
    rep["market"] = update_market(ctx, T, run_id) if ctx.yahoo else {"applied": False}
    # the files this refresh read, with their full sha256 (the run's manifest inputs, 9.5; A1 P9)
    rep["read_files"] = {"yahoo_refresh": list(r.reads), "yahoo_market": rep["market"].pop("read_files", [])}
    return rep


def refresh_weekly(ctx: C.Ctx, T: str, symbols: list[str], inception: dict | None = None, run_id: str = "") -> dict:
    """Saturday: the same refresh for every candidate (data through Friday), with a longer budget."""
    syms = list(dict.fromkeys(list(symbols) + Y["market_symbols"]))
    rep = Refresh(ctx, T, "weekly", inception, budget_s=max(Y["budget_s"], 900), run_id=run_id).run(syms)
    nxt = C.ds(pd.Timestamp(T) + pd.Timedelta(days=1))
    rep["market"] = update_market(ctx, nxt, run_id) if ctx.yahoo else {"applied": False}
    return rep


# --------------------------------------------------------------------------- earnings history and fallback prices

def _timing(ts: pd.Timestamp) -> str:
    t = ts.tz_convert(C.NY) if ts.tzinfo is not None else ts
    hm = t.strftime("%H:%M")
    if hm < "09:30":
        return "am"
    if hm >= "16:00":
        return "pm"
    return ""


def earnings_history(ctx: C.Ctx, singles: list[str], saturday: str) -> dict:
    """Report dates and time stamps (EPS fields dropped) per single-stock underlying ->
    data/raw/letf/live/yahoo/earnings/<saturday>.json."""
    out, failed = {}, []
    yf = ctx.get_yf()
    for s in singles:
        try:
            check_clock(ctx)
        except NoGo as e:
            return {"stopped": str(e), "symbols": len(out), "failed": failed}
        try:
            df = yf.Ticker(s).get_earnings_dates(limit=40)
        except Exception:
            failed.append(s)
            continue
        finally:
            ctx.sleep(1)
        if df is None or len(df) == 0:
            out[s] = []
            continue
        idx = pd.DatetimeIndex(df.index)
        rows = []
        for ts in idx:
            ts = pd.Timestamp(ts)
            t = ts.tz_convert(C.NY) if ts.tzinfo is not None else ts
            rows.append({"date": C.ds(t), "time": t.strftime("%H:%M"), "timing": _timing(ts)})
        out[s] = sorted({(r["date"], r["time"], r["timing"]): r for r in rows}.values(), key=lambda r: r["date"])
    doc = {"saturday": saturday, "fetched_utc": C.iso(ctx.now()), "source": "yfinance get_earnings_dates",
           "fields": "report dates and time stamps only (EPS dropped)", "symbols": out, "failed": failed}
    p = ctx.live / "yahoo" / "earnings" / f"{saturday}.json"
    C.atomic_write_json(p, doc)
    return {"file": str(p), "symbols": len(out), "failed": failed}


def intraday(ctx: C.Ctx, symbols: list[str], T: str, run_id: str) -> dict:
    """pm fallback prices: the latest one-minute bar per symbol -> yahoo/<T>/<run_id>/intraday.json."""
    check_clock(ctx)
    yf = ctx.get_yf()
    frame = yf.download(symbols if len(symbols) > 1 else symbols[0], period="1d", interval="1m",
                        auto_adjust=False, group_by="ticker", threads=True, timeout=Y["timeout_s"], progress=False)
    prices = {}
    for s in symbols:
        sub = _sub(frame, s)
        if sub is None or "Close" not in sub:
            continue
        c = sub["Close"].dropna()
        if len(c):
            ts = pd.Timestamp(c.index[-1])
            prices[s] = {"price": float(c.iloc[-1]), "time": C.iso(ts if ts.tzinfo else ts.tz_localize(C.NY))}
    doc = {"T": T, "run_id": run_id, "fetched_utc": C.iso(ctx.now()), "prices": prices}
    C.atomic_write_json(ctx.live / "yahoo" / T / run_id / "intraday.json", doc)
    return doc
