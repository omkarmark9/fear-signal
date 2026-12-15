"""Grade the single-stock forecast log as outcomes become known.

Reads outputs/single/forecasts.csv (never edits it) and appends to outputs/single/grades.csv one row per forecast,
written once, when its outcome is final. Families (the definitions are the ones the forecasts were made with,
research/single/PREREG.md and outputs/single/forecast_meta_2026-12-14.json):

  terminal     ANT's close on the date vs the level; ties count as the event.
  window       ANT's total return from close a to close b is above zero (a = the as-of close for the first window).
               A window whose event says "void if ANT's first earnings reaction session is not <date>" is void when
               EARNINGS_REACTION (updated once the date is announced) does not hold that date.
  vol          close-to-close realized vol, root mean square of log returns x sqrt(252), from the as-of close
               through the end date, vs the stated ATM implied vol.
  exit         entry at the as-of close; the target fills at the limit, or at the open when the open gaps through
               it; the stop triggers on a close at or below it; otherwise the window's last close. The 2x funds are
               the forecast's modeled funds: a daily-reset NAV built from ANT's bars with the forecast's financing
               rate and all-in costs, open and high (low for the inverse fund) scaled from ANT's bar. Returns are
               after the forecast's half-spreads. The listed fund's own outcome is noted beside it when its bars
               are given.
  trigger      any close-to-close fall of 10% or more (log return <= log 0.9) on a session that is not an earnings
               reaction, in the window; resolves early on the first one.
  conditional  the first such fall with QQQ's close-to-close price return above -2% on that day; the outcome is the
               return from that close to the close 5 sessions later. Void when no trigger occurs by the window's last
               trigger date. Its market number is fixed at the trigger close: the run on the trigger day, given --iv (ANT's
               ATM implied vol, nearest expiry at least 5 sessions out), appends Phi(-0.5 x IV x sqrt(5/252)) to
               outputs/single/market_snapshots.csv, and the grade 5 sessions later uses that snapshot; without one the
               row has no market number.

Terminal, vol, exit and trigger rows were computed with the earnings reaction on ASSUMED_REACTION (2027-02-25). If
the announced reaction session (EARNINGS_REACTION) falls inside a row's window when the assumed one does not, or the
other way round, the row is void: its model and market numbers priced the report in the wrong place (PREREG
Amendment 8). The window is cut at the row's resolution date, so an exit or trigger that resolved before both
dates is graded: its path never reached the report.

A row whose notes say "supersedes <id>" replaces that row. Both are graded; the superseded row's grade names its
replacement (superseded_by) and is left out of the summaries.

Scores: Brier and log loss (probabilities clipped to [0.001, 0.999]) for the model and, when the market has a
number, the market; skill = market loss - model loss (positive = the model beat the market). Value rows (expected
returns) get the squared error of each expected value. Rows with quantiles get the PIT bucket the outcome fell in.

Bars: a CSV with date,ticker,open,high,low,close (Robinhood is the primary source in the scheduled run), or
Yahoo daily bars when --bars is not given. A session counts only once its close is final (--asof, default today
in New York, counts only when the run is after 16:30 ET).

python -m research.single.grade [--bars FILE] [--asof YYYY-MM-DD] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FORECASTS = ROOT / "outputs" / "single" / "forecasts.csv"
GRADES = ROOT / "outputs" / "single" / "grades.csv"
SNAPSHOTS = ROOT / "outputs" / "single" / "market_snapshots.csv"

# Construction constants of the 2026-12-14 forecasts (ant-p1.0): financing rate, borrow, the 2x funds' measured
# all-in annual costs (median fitted cost of 176 +2x and 23 -2x single-stock funds) and the half-spreads.
R_FIN = 0.039
COST = {2.0: 0.11841679587459666, -2.0: 0.14923819809794864}
HALF_SPREAD = {"stock": 0.0005, "ANUU": 0.0004, "ANDD": 0.0008}
LEVER = {"stock": 1.0, "ANUU": 2.0, "ANDD": -2.0}
# ANT's first report: assumed after the close of 2027-02-24, so the reaction session is 2027-02-25, where the model
# paths put it (outputs/single/forecast_meta_2026-12-15_corrections.json; the 2026-12-14 meta said 2027-02-24, which
# rows 077 and 079 used and rows 099-101 correct). Update when the date is announced (Amendment 5 rule); every grade
# row records the set it used.
EARNINGS_REACTION = {"2027-02-25"}
ASSUMED_REACTION = "2027-02-25"
ASSUMPTION_FAMILIES = ("terminal", "vol", "exit", "trigger")
LAST_TRIGGER = pd.Timestamp("2027-03-19")
CLIP = 1e-3
GRADE_COLS = ["forecast_id", "graded_at_utc", "family", "underlying", "resolved_on", "outcome", "realized_value",
              "model_prob", "market_prob", "brier_model", "brier_market", "logloss_model", "logloss_market",
              "skill_brier", "skill_logloss", "model_value", "market_value", "sqerr_model", "sqerr_market",
              "pit_bucket", "bars_source", "earnings_sessions_used", "notes", "superseded_by"]
SNAP_COLS = ["date", "underlying", "quantity", "value", "market_prob", "recorded_at_utc", "bars_source", "note"]
SUPERSEDES_RE = re.compile(r"supersedes (ANT-\d{8}-[a-z]+-\d{3})")
VOID_EARN_RE = re.compile(r"void if ANT's first earnings reaction session is not (\d{4}-\d{2}-\d{2})")


# ------------------------------------------------------------------ bars
def load_bars(path: str | None, tickers=("ANT", "QQQ", "ANUU", "ANDD"), start="2026-12-10") -> tuple[pd.DataFrame, str]:
    if path:
        b = pd.read_csv(path)
        b.columns = [c.lower() for c in b.columns]
        need = {"date", "ticker", "open", "high", "low", "close"}
        missing = need - set(b.columns)
        if missing:
            raise SystemExit(f"bars file lacks {sorted(missing)}")
        b["date"] = pd.to_datetime(b["date"]).dt.normalize()
        return b[list(need)].sort_values(["ticker", "date"]).reset_index(drop=True), f"file:{Path(path).name}"
    import yfinance as yf  # noqa: PLC0415 (only needed without a bars file)
    parts = []
    for t in tickers:
        h = yf.Ticker(t).history(start=start, auto_adjust=False, actions=False)
        if h is None or h.empty:
            continue
        h = h.reset_index()
        h["date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
        parts.append(pd.DataFrame({"date": h["date"], "ticker": t, "open": h["Open"], "high": h["High"],
                                   "low": h["Low"], "close": h["Close"]}))
    if not parts:
        raise SystemExit("no bars from Yahoo")
    return pd.concat(parts, ignore_index=True), "yahoo"


def final_sessions(bars: pd.DataFrame, asof: dt.date) -> pd.DataFrame:
    """Keep only sessions whose close is final as of `asof` (a date whose close has printed)."""
    return bars[bars["date"] <= pd.Timestamp(asof)].copy()


def series(bars: pd.DataFrame, ticker: str) -> pd.DataFrame:
    x = bars[bars["ticker"] == ticker].drop_duplicates("date", keep="last").set_index("date").sort_index()
    return x[["open", "high", "low", "close"]].astype(float)


# ------------------------------------------------------------------ scoring helpers
def brier(p: float, y: int) -> float:
    return float((p - y) ** 2)


def logloss(p: float, y: int) -> float:
    p = min(max(p, CLIP), 1 - CLIP)
    return float(-(y * math.log(p) + (1 - y) * math.log(1 - p)))


def fnum(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


def pit_bucket(row: pd.Series, value: float) -> str:
    qs = [fnum(row.get(k)) for k in ("model_q05", "model_q25", "model_q50", "model_q75", "model_q95")]
    if not all(np.isfinite(qs)) or not np.isfinite(value):
        return ""
    labels = ["<q05", "q05-q25", "q25-q50", "q50-q75", "q75-q95", ">q95"]
    return labels[int(np.searchsorted(qs, value, side="right"))]


def s0_of(row: pd.Series) -> float:
    m = re.search(r"S0 ([0-9.]+)", str(row["data_asof"]))
    if not m:
        raise ValueError(f"{row['forecast_id']}: no S0 in data_asof")
    return float(m.group(1))


def asof_date(row: pd.Series) -> pd.Timestamp:
    return pd.Timestamp(str(row["data_asof"])[:10])


# ------------------------------------------------------------------ path logic shared with the forecasts
def fund_bars(ant: pd.DataFrame, s0: float, L: float) -> pd.DataFrame:
    """The forecast's modeled daily-reset fund, NAV 1 at the as-of close, from ANT's bars."""
    prev = np.concatenate([[s0], ant["close"].to_numpy()[:-1]])
    r_c = ant["close"].to_numpy() / prev - 1.0
    g = 1.0 + L * r_c + (1.0 - L) * R_FIN / 252.0 - COST[L] / 252.0
    nav = np.cumprod(np.maximum(g, 0.0))
    nav_prev = np.concatenate([[1.0], nav[:-1]])
    o = nav_prev * np.maximum(1.0 + L * (ant["open"].to_numpy() / prev - 1.0), 0.0)
    ext = ant["high"].to_numpy() if L > 0 else ant["low"].to_numpy()
    h = nav_prev * np.maximum(1.0 + L * (ext / prev - 1.0), 0.0)
    return pd.DataFrame({"open": o, "high": h, "close": nav}, index=ant.index)


def first_exit(lv: pd.DataFrame, up: float, dn: float, end: pd.Timestamp):
    """Levels relative to entry (1 = entry). Returns (code, value, date, final): +1 target, -1 stop, 0 time exit;
    final is False when neither barrier has been hit and the window has not ended in the bars given."""
    w = lv[lv.index <= end]
    for d, r in w.iterrows():
        if r["open"] >= up or r["high"] >= up:
            return 1, max(r["open"], up), d, True
        if r["close"] <= dn:
            return -1, r["close"], d, True
    if len(w) and w.index[-1] == end:
        return 0, w["close"].iloc[-1], end, True
    return 0, float("nan"), None, False


EXIT_RE = re.compile(r"^(stock|ANUU|ANDD)\b.*?\+(\d+)%/-(\d+)%[^:]*:\s*(target fills|stopped out|return at exit)")


def reaction_assumption_broken(row, resolved_on=None) -> bool:
    """True when the announced reaction session and the assumed one fall on different sides of the row's window,
    cut at the resolution date."""
    a, b = str(row["window_start"]), str(row["window_end"])
    if resolved_on is not None:
        b = min(b, str(pd.Timestamp(resolved_on).date()))
    assumed_in = a <= ASSUMED_REACTION <= b
    actual_in = any(a <= d <= b for d in EARNINGS_REACTION)
    return assumed_in != actual_in


# ------------------------------------------------------------------ resolvers: return (final, outcome, value, date, note)
def resolve_terminal(row, ant):
    d = pd.Timestamp(row["window_end"])
    if d not in ant.index:
        return False, None, None, None, ""
    m = re.search(r"\((>=|<=) \$([0-9.]+)\)", row["event"])
    if not m:
        return False, None, None, None, "unparsed level"
    op, lvl = m.group(1), float(m.group(2))
    c = float(ant.loc[d, "close"])
    # the event's level is printed to the cent; compare on the cent as the event text does (ties count)
    hit = round(c, 2) >= lvl if op == ">=" else round(c, 2) <= lvl
    return True, int(hit), c, d, ""


def resolve_window(row, ant):
    a, b = pd.Timestamp(row["window_start"]), pd.Timestamp(row["window_end"])
    if b not in ant.index:
        return False, None, None, None, ""
    m = VOID_EARN_RE.search(str(row["event"]))
    if m and m.group(1) not in EARNINGS_REACTION:
        return True, "void", None, b, f"void: the earnings reaction session is {';'.join(sorted(EARNINGS_REACTION))}, not {m.group(1)}"
    ca = s0_of(row) if a == asof_date(row) else ant.loc[a, "close"] if a in ant.index else None
    if ca is None:
        return False, None, None, None, "start close missing"
    r = float(ant.loc[b, "close"] / ca - 1.0)
    return True, int(r > 0), r, b, ""


def resolve_vol(row, ant):
    b = pd.Timestamp(row["window_end"])
    if b not in ant.index:
        return False, None, None, None, ""
    c = ant.loc[ant.index <= b, "close"].to_numpy()
    lr = np.diff(np.log(np.concatenate([[s0_of(row)], c])))
    rv = float(math.sqrt(252.0 * np.mean(lr ** 2)))
    iv = float(re.search(r"implied vol ([0-9.]+)", row["event"]).group(1))
    return True, int(rv > iv), rv, b, f"{len(lr)} returns"


def resolve_exit(row, ant, funds_actual):
    m = EXIT_RE.match(row["event"])
    if not m:
        return False, None, None, None, "unparsed exit spec"
    veh, up, dn, kind = m.group(1), 1 + int(m.group(2)) / 100, 1 - int(m.group(3)) / 100, m.group(4)
    end = pd.Timestamp(row["window_end"])
    s0 = s0_of(row)
    lv = ant / s0 if veh == "stock" else fund_bars(ant, s0, LEVER[veh])
    code, val, d, final = first_exit(lv[["open", "high", "close"]], up, dn, end)
    if not final:
        return False, None, None, None, ""
    hs = HALF_SPREAD[veh]
    ret = float(val * (1 - hs) / (1 + hs) - 1.0)
    note = f"exit {'target' if code == 1 else 'stop' if code == -1 else 'time'} on {d.date()}"
    if veh != "stock" and veh in funds_actual and asof_date(row) in funds_actual[veh].index:
        fa = funds_actual[veh]
        lva = fa[fa.index > asof_date(row)] / fa.loc[asof_date(row), "close"]
        ca, va, da, fin = first_exit(lva[["open", "high", "close"]], up, dn, end)
        if fin:
            note += f"; listed {veh}: {'target' if ca == 1 else 'stop' if ca == -1 else 'time'} on {da.date()}, return {va * (1 - hs) / (1 + hs) - 1:+.4f}"
    if kind == "target fills":
        return True, int(code == 1), ret, d, note
    if kind == "stopped out":
        return True, int(code == -1), ret, d, note
    return True, None, ret, d, note


def falls(ant: pd.DataFrame, s0: float, start: pd.Timestamp) -> pd.Series:
    c = ant["close"]
    prev = c.shift(1)
    if len(c):
        prev.iloc[0] = s0
    lr = np.log(c / prev)
    lr = lr[lr.index >= start]
    earn = {pd.Timestamp(x) for x in EARNINGS_REACTION}
    return lr[(lr <= math.log(0.90)) & (~lr.index.isin(earn))]


def resolve_trigger(row, ant):
    a, b = pd.Timestamp(row["window_start"]), pd.Timestamp(row["window_end"])
    f = falls(ant[ant.index <= b], s0_of(row), a)
    if len(f):
        return True, 1, float(f.iloc[0]), f.index[0], f"first fall {f.index[0].date()} log return {f.iloc[0]:+.4f}"
    if b in ant.index:
        return True, 0, None, b, "no fall"
    return False, None, None, None, ""


def qqq_day_return(qqq: pd.DataFrame) -> pd.Series:
    return qqq["close"] / qqq["close"].shift(1) - 1.0


def conditional_trigger(row, ant, qqq):
    """The first session in the window with a qualifying fall (not the earnings reaction) and QQQ above -2%."""
    f = falls(ant[ant.index <= LAST_TRIGGER], s0_of(row), pd.Timestamp(row["window_start"]))
    q0 = qqq_day_return(qqq)
    f = f[[d in q0.index and np.isfinite(q0.loc[d]) and q0.loc[d] > -0.02 for d in f.index]]
    return f.index[0] if len(f) else None


def market_prob_5d(iv: float) -> float:
    """Risk-neutral chance of a positive 5-session return at ATM implied vol iv (carry ignored)."""
    return float(0.5 * math.erfc(0.5 * iv * math.sqrt(5 / 252) / math.sqrt(2)))


def resolve_conditional(row, ant, qqq, asof: pd.Timestamp):
    d0 = conditional_trigger(row, ant, qqq)
    if d0 is None:
        if asof >= LAST_TRIGGER and LAST_TRIGGER in ant.index:
            return True, "void", None, LAST_TRIGGER, f"no qualifying trigger by {LAST_TRIGGER.date()}"
        return False, None, None, None, ""
    q0 = qqq_day_return(qqq)
    i = ant.index.get_loc(d0)
    if i + 5 >= len(ant):
        return False, None, None, None, f"triggered {d0.date()}; waiting for the 5th session"
    r = float(ant["close"].iloc[i + 5] / ant["close"].iloc[i] - 1.0)
    note = f"trigger {d0.date()}, QQQ that day {q0.loc[d0]:+.4f}; exit {ant.index[i + 5].date()}"
    return True, int(r > 0), r, ant.index[i + 5], note


# ------------------------------------------------------------------ supersession and market snapshots
def superseded_map(forecasts: pd.DataFrame) -> dict[str, str]:
    """old id -> the id of the row that supersedes it (the latest one when a row is superseded twice)."""
    out = {}
    for fid, note in zip(forecasts["forecast_id"], forecasts["notes"]):
        for old in SUPERSEDES_RE.findall(str(note)):
            if old != fid:
                out[old] = fid
    return out


def take_snapshots(forecasts: pd.DataFrame, bars: pd.DataFrame, asof: dt.date, iv_now: float | None,
                   existing: set[str], source: str, now_utc: str | None = None) -> list[dict]:
    """Snapshot rows for conditional forecasts whose trigger is the as-of session (one per date)."""
    if iv_now is None or not np.isfinite(iv_now) or iv_now <= 0:
        return []
    bars = final_sessions(bars, asof)
    ant, qqq = series(bars, "ANT"), series(bars, "QQQ")
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    day = pd.Timestamp(asof)
    out = []
    for _, row in forecasts[(forecasts["family"] == "conditional") & (forecasts["underlying"] == "ANT")].iterrows():
        d0 = conditional_trigger(row, ant[ant.index > asof_date(row)], qqq)
        if d0 is None or d0 != day or str(day.date()) in existing or out:
            continue
        out.append({"date": str(day.date()), "underlying": "ANT", "quantity": "atm_iv_nearest_expiry_ge_5_sessions",
                    "value": f"{iv_now:.6f}", "market_prob": f"{market_prob_5d(iv_now):.6f}", "recorded_at_utc": now_utc,
                    "bars_source": source, "note": "trigger close of the drop-rebound conditional"})
    return out


def read_snapshots(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    s = s[s["underlying"] == "ANT"]
    return {d: float(p) for d, p in zip(s["date"], s["market_prob"])}


# ------------------------------------------------------------------ main
def grade(forecasts: pd.DataFrame, bars: pd.DataFrame, source: str, asof: dt.date, done: set[str],
          snapshots: dict[str, float] | None = None, now_utc: str | None = None) -> list[dict]:
    bars = final_sessions(bars, asof)
    ant = series(bars, "ANT")
    qqq = series(bars, "QQQ")
    sup = superseded_map(forecasts)
    snapshots = snapshots or {}
    funds_actual = {t: series(bars, t) for t in ("ANUU", "ANDD") if (bars["ticker"] == t).any()}
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for _, row in forecasts.iterrows():
        fid = row["forecast_id"]
        if fid in done or row["underlying"] != "ANT":
            continue
        a0 = asof_date(row)
        a_bars = ant[ant.index > a0]
        fam = row["family"]
        if fam == "terminal":
            res = resolve_terminal(row, ant)
        elif fam == "window":
            res = resolve_window(row, ant)
        elif fam == "vol":
            res = resolve_vol(row, a_bars)
        elif fam == "exit":
            res = resolve_exit(row, a_bars, funds_actual)
        elif fam == "trigger":
            res = resolve_trigger(row, a_bars)
        elif fam == "conditional":
            res = resolve_conditional(row, a_bars, qqq, pd.Timestamp(asof))
        else:
            continue
        final, y, val, d, note = res
        if not final:
            continue
        if fam in ASSUMPTION_FAMILIES and y != "void" and reaction_assumption_broken(row, d):
            y, val = "void", None
            note = (f"void: the forecast assumed the earnings reaction on {ASSUMED_REACTION}; the announced reaction "
                    f"session {';'.join(sorted(EARNINGS_REACTION))} falls on the other side of this row's window")
        g = {k: "" for k in GRADE_COLS}
        g.update({"forecast_id": fid, "graded_at_utc": now_utc, "family": fam, "underlying": "ANT",
                  "resolved_on": str(pd.Timestamp(d).date()), "bars_source": source,
                  "earnings_sessions_used": ";".join(sorted(EARNINGS_REACTION)), "notes": note,
                  "superseded_by": sup.get(fid, "")})
        if y == "void":
            g["outcome"] = "void"
            out.append(g)
            continue
        if val is not None and np.isfinite(val):
            g["realized_value"] = f"{val:.6f}"
        pm, pq = fnum(row["model_prob"]), fnum(row["market_prob"])
        if fam == "conditional" and not np.isfinite(pq):
            d0 = conditional_trigger(row, a_bars, qqq)
            key = str(d0.date()) if d0 is not None else ""
            if key in snapshots:
                pq = float(snapshots[key])
                g["notes"] += f"; market from the trigger-close snapshot of {key}"
            else:
                g["notes"] += "; no market snapshot at the trigger close"
        if y is not None:
            g["outcome"] = str(int(y))
            if np.isfinite(pm):
                g["model_prob"], g["brier_model"], g["logloss_model"] = f"{pm:.6f}", f"{brier(pm, y):.6f}", f"{logloss(pm, y):.6f}"
            if np.isfinite(pq):
                g["market_prob"], g["brier_market"], g["logloss_market"] = f"{pq:.6f}", f"{brier(pq, y):.6f}", f"{logloss(pq, y):.6f}"
            if np.isfinite(pm) and np.isfinite(pq):
                g["skill_brier"] = f"{brier(pq, y) - brier(pm, y):.6f}"
                g["skill_logloss"] = f"{logloss(pq, y) - logloss(pm, y):.6f}"
        mv, qv = fnum(row["model_value"]), fnum(row["market_value"])
        if val is not None and np.isfinite(val) and fam in ("exit", "window", "conditional"):
            if np.isfinite(mv):
                g["model_value"], g["sqerr_model"] = f"{mv:.6f}", f"{(mv - val) ** 2:.6f}"
            if np.isfinite(qv):
                g["market_value"], g["sqerr_market"] = f"{qv:.6f}", f"{(qv - val) ** 2:.6f}"
        if val is not None and np.isfinite(val):
            g["pit_bucket"] = pit_bucket(row, val)
        out.append(g)
    return out


def default_asof(now: dt.datetime | None = None) -> dt.date:
    from zoneinfo import ZoneInfo  # noqa: PLC0415
    ny = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    if (ny.hour, ny.minute) >= (16, 30):
        return ny.date()
    return ny.date() - dt.timedelta(days=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bars")
    ap.add_argument("--asof")
    ap.add_argument("--iv", type=float, help="ANT ATM implied vol at this close, nearest expiry at least 5 sessions "
                    "out; recorded only when this session is a conditional row's trigger")
    ap.add_argument("--snapshots", default=str(SNAPSHOTS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--forecasts", default=str(FORECASTS))
    ap.add_argument("--grades", default=str(GRADES))
    a = ap.parse_args(argv)
    asof = dt.date.fromisoformat(a.asof) if a.asof else default_asof()
    fc = pd.read_csv(a.forecasts, dtype=str, keep_default_na=False)
    gpath = Path(a.grades)
    done = set(pd.read_csv(gpath, dtype=str)["forecast_id"]) if gpath.exists() else set()
    bars, src = load_bars(a.bars)
    spath = Path(a.snapshots)
    snaps = read_snapshots(spath)
    new_snaps = take_snapshots(fc, bars, asof, a.iv, set(snaps), src)
    for x in new_snaps:
        print(f"  market snapshot {x['date']}: ATM IV {x['value']} -> market {x['market_prob']}")
        snaps[x["date"]] = float(x["market_prob"])
    if new_snaps and not a.dry_run:
        first = not spath.exists()
        with open(spath, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=SNAP_COLS)
            if first:
                w.writeheader()
            w.writerows(new_snaps)
    rows = grade(fc, bars, src, asof, done, snapshots=snaps)
    pending = len(fc) - len(done) - len(rows)
    print(f"as of {asof}: {len(rows)} newly graded, {len(done)} graded before, {pending} pending; bars {src}")
    for g in rows:
        print(f"  {g['forecast_id']}: outcome {g['outcome'] or '-'} value {g['realized_value'] or '-'} "
              f"model {g['model_prob'] or '-'} market {g['market_prob'] or '-'} skill(Brier) {g['skill_brier'] or '-'} | {g['notes']}")
    if a.dry_run or not rows:
        return 0
    new = not gpath.exists()
    with open(gpath, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GRADE_COLS)
        if new:
            w.writeheader()
        for g in rows:
            w.writerow(g)
    summarize(pd.read_csv(gpath, dtype=str))
    return 0


def summarize(g: pd.DataFrame) -> None:
    g = g[g["outcome"].isin(["0", "1"])]
    if "superseded_by" in g.columns:
        g = g[g["superseded_by"].fillna("") == ""]
    if g.empty:
        return
    for fam, x in g.groupby("family"):
        bm = pd.to_numeric(x["brier_model"], errors="coerce")
        bq = pd.to_numeric(x["brier_market"], errors="coerce")
        both = bm.notna() & bq.notna()
        msg = f"  {fam}: {len(x)} graded, model Brier {bm.mean():.4f}"
        if both.any():
            msg += f", market {bq[both].mean():.4f} on the {int(both.sum())} with a market number"
        print(msg)


if __name__ == "__main__":
    sys.exit(main())
