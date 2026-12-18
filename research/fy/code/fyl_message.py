"""The run message `<run_id>.msg.txt` (LIVE_LETF 9.10): at most 8 lines, the fixed closer, no banned word, no dollar
amount, nothing about options or the owner's account. Built from the wide frame only (pair leaders' headline rows)."""
from __future__ import annotations

import math
import re

import pandas as pd

import fyl_common as C

M = C.cfg()["message"]
BLOCK_FLAGS = ("no_live_quote", "stale_quote", "quote_mismatch", "state_stale")
_DOLLAR = re.compile(r"\$\s*\d|\d\s*(usd|dollars?)\b", re.I)


def _p(x) -> str:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if math.isnan(f) else f"{f:.2f}"


def _pair(r) -> str:
    return f"{r['ticker']} tp {_p(r['p_tp_m'])}|{_p(r['p_tp_c'])} st {_p(r['p_stop_m'])}|{_p(r['p_stop_c'])}"


def _flags(x) -> set[str]:
    return {f.split(":")[0] for f in str(x or "").split(";") if f}


def banned_hits(text: str) -> list[str]:
    hits = []
    low = text.lower()
    for w in M["banned"]:
        if re.search(r"(?<![a-z0-9])" + re.escape(w.lower()) + r"(?![a-z0-9])", low):
            hits.append(w)
    if _DOLLAR.search(text):
        hits.append("dollar amount")
    return hits


def build(kind: str, T: str, run_id: str, wide: pd.DataFrame, market: dict, info: dict) -> str:
    """info: model_version, cmp_version, wide_sha8, sealed_hm, warnings (list of codes), universe_in, universe_out,
    rerun_of, runs_dir (the folder line 7 names: a rehearsal's own), universe_old_days (set only when the universe
    snapshot is from an earlier week than T's, more than 6 days old: a note on line 6)."""
    lead = wide[(wide["pair_rank"].astype(int) == 1)].copy()
    n_funds, n_pairs = len(wide), int(wide["pair_id"].nunique())
    if kind == "am":
        l1 = f"FY am {T} | preview, not the record (the pm run is)"
    else:
        l1 = (f"FY pm {T} | entry at today's close | {n_funds} funds, {n_pairs} pairs | model {info['model_version']}"
              f" vs {info['cmp_version']} | {C.cfg()['run']['rule_status_v1']}")
    v = market.get("vix")
    band = market.get("vix_band") or "-"
    r50 = market.get("vix_ratio50")
    x = market.get("vix_vix3m")
    y = market.get("vxn")
    l2 = (f"Market (context only): VIX {_p(v) if v is not None else '-'} ({band}; 50-session ratio {_p(r50)}) | "
          f"VIX/VIX3M {_p(x)} (prev close) | VXN {_p(y)} (prev close)")
    if kind == "pm" and market.get("selloff_state") == "provisional" and market.get("new_episode_possible") \
            and market.get("episode_level"):
        l2 += f" | if VIX closes at or above {float(market['episode_level']):.2f}, this run is an episode record"
    ok = lead[(lead["hold_eff"].fillna(0).astype(float) >= 5) & lead["p_tp_m"].notna() & lead["p_tp_c"].notna()]
    ok = ok[[not (_flags(f) & set(BLOCK_FLAGS)) for f in ok["flags"]]]
    ok = ok.assign(tilt=(ok["p_tp_m"] - ok["p_tp_c"]) - (ok["p_stop_m"] - ok["p_stop_c"]),
                   cap=pd.to_numeric(ok["capacity_usd"], errors="coerce").fillna(0.0))
    up = ok.sort_values(["tilt", "cap", "ticker"], ascending=[False, False, True]).head(3)
    dn = ok.sort_values(["tilt", "cap", "ticker"], ascending=[True, False, True]).head(3)
    l3 = "Model tilts to tp: " + ("; ".join(_pair(r) for _, r in up.iterrows()) or "none")
    l4 = "Model tilts to st: " + ("; ".join(_pair(r) for _, r in dn.iterrows()) or "none")
    no = wide[wide["netoptics"].astype(int) == 1]
    eh = wide[wide["earn_in_hold"].astype(str).isin(["1", "1.0"]) & (wide["pair_rank"].astype(int) == 1)]
    eh_items = [f"{r['ticker']} {str(r['earn_next'])[5:10]}" for _, r in eh.iterrows() if str(r.get("earn_next") or "")]
    l5 = _line5(no, eh_items, int(M.get("line5_max_chars", 200)))
    fl = [_flags(f) for f in wide["flags"]]
    n_cut = int(wide["earn_in_hold"].astype(str).isin(["1", "1.0"]).sum())      # earn_block funds included
    blocked = [t for t, f in zip(wide["ticker"], fl) if "earn_block" in f]
    n_wide = sum(1 for f in fl if "wide_spread" in f)
    n_stale = sum(1 for f in fl if f & {"state_stale", "stale_quote", "yahoo_stale"})
    sell = market.get("selloff_state") or "none"
    sell_txt = "selloff provisional" if sell == "provisional" else ("selloff day (prev close)" if sell == "day"
                                                                     else "none")
    age = info.get("universe_old_days")                 # the snapshot is from an earlier week (A1 P10, L4, HO-3)
    age_txt = f" (snapshot {int(age)} days old)" if age else ""
    l6 = (f"Flags: earnings cut {n_cut} (blocked: {','.join(blocked) or 'none'}) | wide spread {n_wide} | universe "
          f"+{info.get('universe_in', 0)}/-{info.get('universe_out', 0)}{age_txt} | stale {n_stale} | {sell_txt}")
    w = info.get("warnings") or []
    extra = " (+grid, run.json)" if kind == "pm" else " (+run.json)"
    runs = str(info.get("runs_dir") or "outputs/fy/runs").rstrip("/")         # a rehearsal: its own folder (A1)
    l7 = (f"Files: {runs}/{run_id}.csv{extra} sha256 {info['wide_sha8']} | sealed {info['sealed_hm']} ET | "
          f"warnings: {', '.join(w) if w else 'none'}")
    lines = [l1, l2, l3, l4, l5, l6, l7]
    lines = [_scrub(x) for x in lines]
    return "\n".join(lines + [M["closer"]]) + "\n"


def _fit(items: list[str], room: int) -> str:
    """The first items that fit in ``room`` characters, then "+k more" for the rest; "none" when there are none."""
    if not items:
        return "none"
    shown: list[str] = []
    for i, it in enumerate(items):
        rest = len(items) - i - 1
        cand = ", ".join(shown + [it]) + (f" +{rest} more" if rest else "")
        if len(cand) > room:
            break
        shown.append(it)
    rest = len(items) - len(shown)
    if not shown:
        return f"+{rest} more"
    return ", ".join(shown) + (f" +{rest} more" if rest else "")


def _line5(no: pd.DataFrame, eh_items: list[str], limit: int) -> str:
    """Line 5 within ``limit`` characters (A1 P10): up to three networking/optics leaders, then the funds with earnings
    in the hold as far as they fit, then "+k more"."""
    lead = no[no["pair_rank"].astype(int) == 1]
    line = ""
    for n_show in (3, 2, 1, 0):
        shown = lead.head(n_show)
        more = len(no) - len(shown)
        head = (f"Networking/optics ({len(no)} funds): " + ("; ".join(_pair(r) for _, r in shown.iterrows()) or "none")
                + (f" (+{more} in file)" if more > 0 else "") + " | earnings in hold: ")
        line = head + _fit(eh_items, limit - len(head))
        if len(line) <= limit:
            return line
    return line[:limit]


def _scrub(line: str) -> str:
    """Replace any banned word that slipped in through a ticker or a warning code by '?' (never silently drop a
    line)."""
    for w in M["banned"]:
        line = re.sub(r"(?i)(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", "?", line)
    return _DOLLAR.sub("?", line)


def failure(kind: str, T: str, step: str, reason: str) -> str:
    rec = f"{T}_am (fallback_am)" if kind == "pm" else "none yet"
    line = f"FY {kind} {T} FAILED at {step}: {reason} | record: {rec}"
    return _scrub(line)[:400] + "\n"


def check(text: str) -> list[str]:
    """Problems with a message (tests and the run's own self-check)."""
    lines = text.rstrip("\n").split("\n")
    out = []
    if len(lines) > M["max_lines"]:
        out.append("more than 8 lines")
    if lines and len(lines) > 1 and lines[-1] != M["closer"]:
        out.append("closer missing")
    for ln in lines[:-1] if len(lines) > 1 else lines:
        h = banned_hits(ln)
        if h:
            out.append(f"banned: {h}")
    return out
