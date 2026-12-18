"""The weekly universe build (LIVE_LETF section 4): Saturday, from data through Friday's close, fixed for the week.

A fund is in when it is trading, modeled (daily reset with an underlying_key of group a_broad, a_broad_other,
b_sector or c_single, whose live proxy has bars; d_gold and d_treasury are out in v1), seasoned (60 own sessions),
has capacity_usd = min(0.01 x ADV60, 0.005 x assets) >= 35,000 and Friday's close >= $3, and is not halted.
Outputs: outputs/fy/universe/<monday>.csv (one row per candidate, columns of 9.8) and <monday>.json (counts by group,
entries and exits against the previous week, near misses, input sha256). Data come through fyl_state (purpose
`universe`, cap 63), never through a guarded loader.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import fyl_common as C
import fyl_state as S

UNI = C.cfg()["universe"]
COLUMNS = ["ticker", "status", "issuer", "fund_name", "group", "subgroup", "model_group", "underlying_key", "u_proxy",
           "leverage", "pair_id", "pair_rank", "etn", "ai_tag", "ai_leg", "netoptics", "expense_ratio", "cost_c",
           "cost_basis", "sessions_own", "last_close", "last_close_date", "adv60_usd", "aum_usd", "aum_src",
           "aum_asof", "capacity_usd", "near_floor", "low_price", "pass", "reason"]


def monday_after(day) -> str:
    d = pd.Timestamp(day).normalize()
    return C.ds(d + pd.Timedelta(days=(7 - d.weekday()) % 7 or 7))


def saturday_on_or_before(day) -> str:
    """The Saturday on or before ``day``: the weekly build a day belongs to (review HO-2). A weekly dated on a weekday
    (a rehearsal, a by-hand rebuild after a failed Saturday build) builds the snapshot of that day's week (Monday
    after this Saturday), never the next week's."""
    d = pd.Timestamp(day).normalize()
    return C.ds(d - pd.Timedelta(days=(d.weekday() - 5) % 7))


def friday_of(saturday) -> str:
    """The last session on or before the Friday before ``saturday`` (data through Friday's close)."""
    return C.session_before(pd.Timestamp(saturday) + pd.Timedelta(days=0))


def proxy_of(key, group: str, underlying_proxy) -> str | None:
    if key is None or (isinstance(key, float) and math.isnan(key)) or not str(key).strip():
        return None
    key = str(key)
    if group == "c_single":
        return key
    if key in UNI["proxy_map"]:
        return UNI["proxy_map"][key]
    tok = str(underlying_proxy or "").strip().split()
    return tok[0] if tok else None


TICKER = __import__("re").compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")


def yahoo_proxies(uni: pd.DataFrame) -> list[str]:
    """The proxy tickers of a universe table's rows, by proxy_of (as the build derives u_proxy), never the raw
    underlying_proxy text (A1, P3: "XLE (total-return proxy)" is not a ticker). Anything that does not look like a
    ticker is left out."""
    out = set()
    for k, g, p in zip(uni.get("underlying_key", []), uni.get("group", []), uni.get("underlying_proxy", [])):
        t = proxy_of(k, str(g), p)
        if isinstance(t, str) and TICKER.match(t):
            out.add(t)
    return sorted(out)


def _segments() -> dict[str, str]:
    try:
        from fearsignal import universe as fu          # src/fearsignal/universe.py, read-only
        return {m.ticker: m.segment for m in fu.members()}
    except Exception:                                  # noqa: BLE001 - tags are context only
        return {}


def ai_tag(key: str | None, model_group: str | None, segs: dict) -> str:
    if not key:
        return ""
    if model_group == "single":
        return segs.get(key, "")
    if key in UNI["idx_semis"]:
        return "idx_semis"
    if key in UNI["idx_ai_heavy"]:
        return "idx_ai_heavy"
    return ""


def _blank(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, str) and not x.strip())


def build(ctx: C.Ctx, run_id: str, saturday: str, fu_paths=(), write: bool = True,
          warnings: list[str] | None = None) -> dict:
    """Build the week's snapshot. Returns {csv, json, frame, summary}. ``warnings`` (the weekly's lost Robinhood
    calls, A1 P1) are kept in the summary."""
    rd = S.Reader(ctx, run_id)
    tabs = rd.csvs("universe", [ctx.universe_csv, ctx.costs_csv, ctx.members_csv])
    uni = tabs[str(ctx.universe_csv)].copy()
    costs = tabs.get(str(ctx.costs_csv), pd.DataFrame(columns=["file", "cost", "own_basis"]))
    members = tabs.get(str(ctx.members_csv), pd.DataFrame(columns=["ticker", "leg"]))
    friday = friday_of(saturday)
    groups = UNI["groups"]
    uni["model_group"] = uni["group"].map(groups)
    uni["u_proxy"] = [proxy_of(k, g, p) for k, g, p in zip(uni["underlying_key"], uni["group"],
                                                          uni["underlying_proxy"])]
    uni["u_proxy"] = [p if isinstance(p, str) and p else "" for p in uni["u_proxy"]]
    cand_proxies = sorted({p for p, g in zip(uni["u_proxy"], uni["group"]) if p and g in groups})
    inp = S.universe_inputs(rd, friday, uni, cand_proxies, list(fu_paths))
    segs = _segments()
    legs = dict(zip(members.get("ticker", []), members.get("leg", [])))
    cost_by = {str(r["file"]): r for r in costs.to_dict("records")}
    rows = []
    try:
        aum_cut = C.sessions_before(pd.Timestamp(friday) + pd.Timedelta(days=1), UNI["aum_stale_sessions"] + 1)[0]
    except Exception:
        aum_cut = None
    for r in uni.to_dict("records"):
        tk = str(r["ticker"])
        key = None if _blank(r.get("underlying_key")) else str(r["underlying_key"])
        L = int(round(float(r["leverage"]))) if not _blank(r.get("leverage")) else 0
        mg = groups.get(str(r["group"]))
        grp = ("inverse" if L < 0 else mg) if mg else ""
        sub = f"inverse_{mg}" if (mg and L < 0) else ""
        pair = f"{key}_L{L:+d}" if key else ""
        fi = inp["funds"].get(tk, {})
        fu = inp["fundamentals"].get(tk)
        if fu and fu.get("market_cap"):
            aum, aum_src, aum_asof = fu["market_cap"], "rh_market_cap", fu.get("market_date")
        else:
            aum = None if _blank(r.get("current_aum_usd")) else float(r["current_aum_usd"])
            aum_src, aum_asof = ("letf_universe" if aum is not None else ""), str(r.get("source_read_date") or "")
        adv = fi.get("adv60_usd")
        cap = None
        if adv is not None and aum is not None:
            cap = min(UNI["adv_share"] * adv, UNI["aum_share"] * aum)
        elif adv is not None:
            cap = UNI["adv_share"] * adv
        cost = cost_by.get(pair, {})
        name = str(r.get("fund_name") or "")
        etn = int("ETN" in name or str(r.get("issuer")) == UNI["etn_issuer"])
        tag = ai_tag(key, mg, segs)
        leg = legs.get(key, "") if key else ""
        leg = "" if _blank(leg) else str(leg)
        netop = int(tag == UNI["netoptics_segment"] or leg in UNI["netoptics_legs"])
        lc = fi.get("last_close")
        reason = ""
        status = str(r.get("status"))
        if status == "closed":
            reason = "closed"
        elif status == "closing":
            reason = "closing"
        elif str(r["group"]) in UNI["cross_asset"]:
            reason = "cross_asset_v1"
        elif not key or not mg or L not in UNI["leverages"]:
            reason = "no_model"
        elif not inp["proxy_has_bars"].get(r["u_proxy"]):
            reason = "no_proxy_bars"
        elif fi.get("sessions_own", 0) < UNI["min_sessions"]:
            reason = "unseasoned"
        elif cap is None or cap < UNI["capacity_min"]:
            reason = "capacity"
        elif lc is None or lc < UNI["price_min"]:
            reason = "price"
        elif fi.get("halted"):
            reason = "halted"
        rows.append({"ticker": tk, "status": status, "issuer": r.get("issuer"), "fund_name": name, "group": grp,
                     "subgroup": sub, "model_group": mg or "", "underlying_key": key or "",
                     "u_proxy": r["u_proxy"] or "", "leverage": L, "pair_id": pair, "pair_rank": None, "etn": etn,
                     "ai_tag": tag, "ai_leg": leg, "netoptics": netop,
                     "expense_ratio": None if _blank(r.get("expense_ratio")) else float(r["expense_ratio"]),
                     "cost_c": None if _blank(cost.get("cost")) else float(cost["cost"]),
                     "cost_basis": "" if _blank(cost.get("own_basis")) else str(cost["own_basis"]),
                     "sessions_own": int(fi.get("sessions_own", 0)), "last_close": lc,
                     "last_close_date": fi.get("last_close_date"), "adv60_usd": adv, "aum_usd": aum,
                     "aum_src": aum_src, "aum_asof": aum_asof, "capacity_usd": cap,
                     "near_floor": int(cap is not None and cap < UNI["near_floor"]),
                     "low_price": int(lc is not None and lc < UNI["low_price"]), "pass": int(reason == ""),
                     "reason": reason, "_aum_stale": bool(aum_cut and aum_asof and aum_asof < aum_cut)})
    df = pd.DataFrame(rows)
    ok = df[df["pass"] == 1].copy()
    ok["_er"] = ok["expense_ratio"].fillna(9.0)
    ok = ok.sort_values(["pair_id", "capacity_usd", "_er", "ticker"], ascending=[True, False, True, True])
    ok["pair_rank"] = ok.groupby("pair_id").cumcount() + 1
    df.loc[ok.index, "pair_rank"] = ok["pair_rank"]
    df["pair_rank"] = df["pair_rank"].astype("Int64")
    aum_stale = sorted(df.loc[df["_aum_stale"] & (df["pass"] == 1), "ticker"])
    df = df.drop(columns=["_aum_stale"])[COLUMNS].sort_values(["pass", "group", "pair_id", "pair_rank", "ticker"],
                                                              ascending=[False, True, True, True, True])
    df = df.reset_index(drop=True)
    monday = monday_after(saturday)
    out_dir = ctx.out / "universe"
    prev_dir = ctx.universe_dir                     # its own tree's snapshots (a rehearsal: its own, A1 P2)
    prev = sorted(p for p in prev_dir.glob("*.csv") if p.stem < monday) if prev_dir.exists() else []
    prev_in = set()
    if prev:
        pv = pd.read_csv(prev[-1])
        prev_in = set(pv.loc[pv["pass"] == 1, "ticker"])
    now_in = set(df.loc[df["pass"] == 1, "ticker"])
    passing = df[df["pass"] == 1]
    near = df[(df["pass"] == 0) & df["reason"].isin(["capacity", "price", "unseasoned"])]
    summary = {"monday": monday, "saturday": saturday, "friday": friday, "built_utc": C.iso(ctx.now()),
               "run_id": run_id, "n_candidates": int(len(df)), "n_pass": int(len(passing)),
               "n_pairs": int(passing["pair_id"].nunique()),
               "by_group": {g: {"funds": int((passing["group"] == g).sum()),
                                "pairs": int(passing.loc[passing["group"] == g, "pair_id"].nunique())}
                            for g in ("broad", "sector", "single", "inverse")},
               "reasons": {k: int(v) for k, v in df.loc[df["pass"] == 0, "reason"].value_counts().items()},
               "entries": sorted(now_in - prev_in) if prev else [], "exits": sorted(prev_in - now_in) if prev else [],
               "previous": prev[-1].name if prev else None,
               "near_misses": [{"ticker": x.ticker, "reason": x.reason,
                                "capacity_usd": None if pd.isna(x.capacity_usd) else round(float(x.capacity_usd)),
                                "last_close": None if pd.isna(x.last_close) else round(float(x.last_close), 4)}
                               for x in near.itertuples(index=False)][:40],
               "netoptics": sorted(passing.loc[passing["netoptics"] == 1, "ticker"]),
               "aum_stale": aum_stale,
               "inputs": {ctx.rel(p): C.sha256_file(p) for p in (ctx.universe_csv, ctx.costs_csv, ctx.members_csv)
                          if Path(p).exists()} | {ctx.rel(Path(p)): C.sha256_file(p) for p in fu_paths},
               "read_log_lines": rd.line_range(), "warnings": list(warnings or [])}
    res = {"frame": df, "summary": summary, "monday": monday}
    if write:
        csv_p, js_p = out_dir / f"{monday}.csv", out_dir / f"{monday}.json"
        csv_sha = C.atomic_write_text(csv_p, df.to_csv(index=False, lineterminator="\n"))
        summary["csv_sha256"] = csv_sha
        C.atomic_write_json(js_p, summary)
        res.update({"csv": csv_p, "json": js_p})
    return res


def aum_stale_tickers(summary_path) -> set[str]:
    doc = C.read_json(summary_path, {}) or {}
    return set(doc.get("aum_stale", []))
