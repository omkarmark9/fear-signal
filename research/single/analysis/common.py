"""Shared loaders and test helpers for the single-stock study (research only; no orders).

Run every script with python -I; this module puts the study code and the repo's src on sys.path itself.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ST = Path("/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant")
REPO = Path("/home/user/fear-signal")
for p in (str(ST / "code"), str(REPO / "src"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from research.single import events as ev  # noqa: E402

SPAN0, SPAN1 = pd.Timestamp("2022-01-03"), pd.Timestamp("2026-12-11")
RES = ST / "results"


def load_prices(extra: list[str] | None = None) -> pd.DataFrame:
    """Long daily bars: IPO panel + core (ANT excluded) + the repo's daily file (AI universe, ETFs)."""
    parts = [pd.read_parquet(ST / "data" / "panel_ipo.parquet"), pd.read_parquet(ST / "data" / "core.parquet")]
    d = pd.read_parquet(REPO / "data/raw/edge/yahoo/daily_2021_20261210.parquet")
    parts.append(d[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]])
    t = pd.read_parquet(REPO / "data/raw/trade_ohlcv_live.parquet")
    t = t[t["date"] > d["date"].max()]
    parts.append(t[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]])
    for f in extra or []:
        parts.append(pd.read_parquet(f))
    keep = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    px = pd.concat([x[keep] for x in parts], ignore_index=True)
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.drop_duplicates(["ticker", "date"], keep="first")
    px = px[px["ticker"] != "ANT"]
    return px.sort_values(["ticker", "date"]).reset_index(drop=True)


def sessions(px: pd.DataFrame) -> pd.DatetimeIndex:
    s = px.loc[px["ticker"] == "SPY", "date"]
    return pd.DatetimeIndex(sorted(s.unique()))


def nonchain_episodes(i0: np.ndarray, k: int = 5) -> np.ndarray:
    """Amendment 1 item 5: in date order an episode starts at the first unassigned event; every event whose
    day 0 is within k sessions after that start joins it."""
    i0 = np.asarray(i0, int)
    order = np.argsort(i0, kind="stable")
    ep = np.empty(len(i0), int)
    g, start = -1, None
    for j in order:
        if g < 0 or i0[j] - start > k:
            g += 1
            start = i0[j]
        ep[j] = g
    return ep


def one_sided_p(t: float, df: float, sign: int, dist: str = "t") -> float:
    if not np.isfinite(t):
        return float("nan")
    z = sign * t
    return float(stats.t.sf(z, df) if dist == "t" else stats.norm.sf(z))


def episode_test(values: pd.Series, i0: pd.Series, dates: pd.Series, sign: int, *, k: int = 5,
                 entry_vix: pd.Series | None = None, label: str = "") -> dict:
    """Episode-level test of mean = 0 against the predicted sign, plus companions and the calm/volatile split."""
    df = pd.DataFrame({"v": values, "i0": i0, "d": dates}).dropna(subset=["v"])
    if entry_vix is not None:
        df["vix"] = entry_vix.reindex(df.index)
    if df.empty:
        return {"label": label, "n_events": 0, "n_episodes": 0}
    df["ep"] = nonchain_episodes(df["i0"].to_numpy(), k)
    g = df.groupby("ep")
    E = pd.DataFrame({"v": g["v"].mean(), "d": g["d"].min(), "n": g.size()})
    if entry_vix is not None:
        E["vix"] = g["vix"].first()
    y = E["v"].to_numpy(float)
    N = len(y)
    out = {"label": label, "sign_predicted": sign, "n_events": int(len(df)), "n_episodes": int(N),
           "mean": float(y.mean()), "median": float(np.median(y)),
           "frac_against": float(np.mean(sign * y < 0)), "worst": float(y[np.argmin(sign * y)]),
           "best": float(y[np.argmax(sign * y)]),
           "event_mean": float(df["v"].mean()), "event_median": float(df["v"].median())}
    if N >= 2:
        sd = float(y.std(ddof=1))
        t = float(y.mean() / (sd / math.sqrt(N))) if sd > 0 else float("nan")
        out.update(sd=sd, se=sd / math.sqrt(N), t=t, p_one=one_sided_p(t, N - 1, sign))
        npos = int((sign * y > 0).sum()); nneg = int((sign * y < 0).sum())
        out["p_sign_one"] = float(stats.binomtest(npos, npos + nneg, 0.5, alternative="greater").pvalue) \
            if npos + nneg else float("nan")
        months = E["d"].dt.to_period("M").astype(str).to_numpy()
        w = ev.wild_cluster_bootstrap_mean(y, months, B=9999, seed=0,
                                           alternative="greater" if sign > 0 else "less")
        out.update(wcb_G=w["G"], p_wcb_one=w["p"])
    if entry_vix is not None and N >= 2:
        for name, m in (("calm", E["vix"] < 20), ("volatile", E["vix"] >= 20)):
            yy = E.loc[m, "v"].to_numpy(float)
            r = {"n": int(len(yy))}
            if len(yy):
                r["mean"] = float(yy.mean())
            if len(yy) >= 2 and yy.std(ddof=1) > 0:
                r["t"] = float(yy.mean() / (yy.std(ddof=1) / math.sqrt(len(yy))))
            out[name] = r
        a = E.loc[E["vix"] < 20, "v"].to_numpy(float)
        b = E.loc[E["vix"] >= 20, "v"].to_numpy(float)
        if len(a) >= 2 and len(b) >= 2:
            tt = stats.ttest_ind(a, b, equal_var=False)
            out["calm_minus_volatile"] = {"diff": float(a.mean() - b.mean()), "t": float(tt.statistic)}
        out["regime_consistent"] = bool(len(a) and len(b) and sign * a.mean() > 0 and sign * b.mean() > 0)
    out["episodes"] = [{"d": str(r.d.date()), "n": int(r.n), "v": float(r.v)} for r in E.itertuples()]
    return out


def nw_mean_test(x: pd.Series, lags: int = 10) -> dict:
    import statsmodels.api as sm
    x = x.dropna()
    fit = sm.OLS(x.to_numpy(float), np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"n_days": int(len(x)), "mean": float(fit.params[0]), "t_nw": float(fit.tvalues[0])}


def nw_alpha(y: pd.Series, xm: pd.Series, lags: int = 10) -> dict:
    import statsmodels.api as sm
    d = pd.concat([y.rename("y"), xm.rename("x")], axis=1).dropna()
    fit = sm.OLS(d["y"].to_numpy(float), sm.add_constant(d["x"].to_numpy(float))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"n_days": int(len(d)), "alpha": float(fit.params[0]), "t_alpha": float(fit.tvalues[0]),
            "beta": float(fit.params[1]), "ann_alpha": float(fit.params[0] * 252)}


def vix_series(px: pd.DataFrame) -> pd.Series:
    v = px[px["ticker"] == "^VIX"].set_index("date")["close"]
    return v.sort_index()


def save(name: str, obj: dict) -> None:
    (RES / "tier1").mkdir(parents=True, exist_ok=True)
    (RES / "tier1" / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))


def earnings_reaction_sessions(px: pd.DataFrame, cal: pd.DatetimeIndex):
    """Amendment 5: reaction session of every earnings report (Nasdaq calendar, 2021-12 .. 2027-02).

    1. Nasdaq timing when supplied: pre-market -> the report's own session; after-hours -> the next session.
    2. Else Robinhood's timing for the same symbol, report date within one calendar day: pm -> next, am -> own.
    3. Else the volume rule: whichever of the own session and the next has the higher share volume (tie or a
       missing bar -> own session). Volume only, never returns.
    Returns ({symbol: sorted reaction sessions}, stats). Accuracy of rule 3 is measured on reports whose timing is
    known from rules 1-2."""
    import json as _json
    E = pd.read_parquet(ST / "data" / "earnings_nasdaq_2021_2027.parquet")
    E = E.rename(columns=str.lower)
    E["sym"] = E["symbol"].astype(str).str.upper().str.replace(".", "-", regex=False).str.replace("/", "-", regex=False)
    E["d"] = pd.to_datetime(E["report_date"]).dt.normalize()
    E = E.drop_duplicates(["sym", "d"])
    rh = {}
    for f in (REPO / "data/raw/earnings_calendar.json", REPO / "data/raw/edge/earnings_rh_2021-12_2023-10.json"):
        try:
            d = _json.loads(Path(f).read_text())
        except FileNotFoundError:
            continue
        for r in d["rows"]:
            s = str(r["symbol"]).upper().replace(".", "-")
            dt, tm = (r["report"].get("date"), r["report"].get("timing")) if "report" in r else (r.get("date"), r.get("timing"))
            if dt and str(tm).lower() in ("am", "pm"):
                rh.setdefault(s, []).append((pd.Timestamp(dt).normalize(), str(tm).lower()))
    vol = px.set_index(["ticker", "date"])["volume"]
    vol = vol[~vol.index.duplicated()]

    def own_next(d):
        i = cal.searchsorted(d)
        if i >= len(cal):
            return None, None
        return cal[i], (cal[i + 1] if i + 1 < len(cal) else None)

    out, how, check = {}, {"nasdaq": 0, "robinhood": 0, "volume": 0}, []
    rh_syms_used = set()
    for s, d, t in zip(E["sym"], E["d"], E["time"].astype(str)):
        own, nxt = own_next(d)
        if own is None:
            continue
        after_known = None
        if "after" in t:
            after_known, src = True, "nasdaq"
        elif "pre-market" in t:
            after_known, src = False, "nasdaq"
        else:
            for dd, tm in rh.get(s, []):
                if abs((dd - d).days) <= 1:
                    after_known, src = (tm == "pm"), "robinhood"
                    rh_syms_used.add(s)
                    break
        # report dated on a non-session (weekend/holiday): the first session after it is the reaction either way
        if own != d:
            react = own
            src = src if after_known is not None else "volume"
        elif after_known is not None:
            react = nxt if (after_known and nxt is not None) else own
        else:
            v0, v1 = vol.get((s, own), np.nan), vol.get((s, nxt), np.nan) if nxt is not None else np.nan
            react = nxt if (np.isfinite(v0) and np.isfinite(v1) and v1 > v0) else own
            src = "volume"
        if after_known is not None and own == d and nxt is not None:
            v0, v1 = vol.get((s, own), np.nan), vol.get((s, nxt), np.nan)
            if np.isfinite(v0) and np.isfinite(v1):
                check.append((bool(after_known), bool(v1 > v0)))
        how[src] += 1
        out.setdefault(s, set()).add(react)
    # symbols absent from Nasdaq: Robinhood rows only (rule 2 as the source)
    for s, rows in rh.items():
        if s in out:
            continue
        for dd, tm in rows:
            own, nxt = own_next(dd)
            if own is None:
                continue
            out.setdefault(s, set()).add(nxt if (tm == "pm" and own == dd and nxt is not None) else own)
            how["robinhood"] += 1
    acc = (float(np.mean([a == b for a, b in check])) if check else float("nan"))
    stats = {"rows_by_rule": how, "volume_rule_accuracy_on_known": acc, "n_known_checked": len(check),
             "after_close_share_known": float(np.mean([a for a, _ in check])) if check else float("nan")}
    return {s: sorted(v) for s, v in out.items()}, stats
