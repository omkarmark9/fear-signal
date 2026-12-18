"""The hook for frozen F + y rules (LIVE_LETF section 16).

v1: research/fy/results/FINALISTS.json is absent, so every fund gets rule_status `no tested rule yet` and empty rule
columns. When FINALISTS.json exists, a rule fills the columns only when every condition of section 16 holds; anything
short of that leaves the columns empty and says why in rule_status. The hook never changes a forecast column: it
returns its own frame keyed by ticker and the caller joins the rule columns only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd

import fyl_common as C

RULE_COLUMNS = ["rule_status", "rule_F", "rule_tp", "rule_stop", "rule_hold", "rule_size", "rule_id", "rule_hash"]
V1_STATUS = C.cfg()["run"]["rule_status_v1"]


def _empty(tickers, status: str) -> pd.DataFrame:
    """Every rule column as an object column (a rule may put numbers in rule_tp, rule_hold and rule_size)."""
    idx = pd.Index([str(t) for t in tickers], name="ticker")
    cols = {c: pd.Series([status if c == "rule_status" else ""] * len(idx), index=idx, dtype=object)
            for c in RULE_COLUMNS}
    return pd.DataFrame(cols, index=idx)


def _rule(finalists_path: Path):
    doc = json.loads(Path(finalists_path).read_text())
    rules = doc.get("rules") if isinstance(doc, dict) else None
    rules = rules if isinstance(rules, list) else ([doc] if isinstance(doc, dict) else [])
    for r in rules:
        if r.get("holdout_passed") is True and r.get("read_record") and isinstance(r.get("live_hook"), dict):
            return r
    return None


def _load_isolated(path: Path, function: str):
    spec = importlib.util.spec_from_file_location(f"fy_rule_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}",
                                                  str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                      # a fresh module object, never put in sys.modules
    return getattr(mod, function)


def apply(rows: pd.DataFrame, run_ctx: dict, finalists_path, promotion_path) -> pd.DataFrame:
    """rows: one row per fund (the wide file's forecast and state columns). Returns a frame indexed by ticker with
    RULE_COLUMNS. Never modifies ``rows``."""
    tickers = list(rows["ticker"].astype(str))
    fp = Path(finalists_path) if finalists_path else None
    if fp is None or not fp.exists():
        return _empty(tickers, V1_STATUS)
    try:
        rule = _rule(fp)
    except (OSError, ValueError):
        return _empty(tickers, "FINALISTS.json unreadable: no rule applied")
    if rule is None:
        return _empty(tickers, V1_STATUS)
    hook = rule["live_hook"]
    rid = str(rule.get("id") or rule.get("rule_id") or "")
    mod_path = C.CODE / str(hook.get("module", ""))
    try:
        if not mod_path.resolve().is_relative_to(C.CODE.resolve()) or not mod_path.exists():
            return _empty(tickers, f"rule {rid}: hook module missing")
        if C.sha256_file(mod_path) != hook.get("sha256"):
            return _empty(tickers, f"rule {rid}: hook module sha256 differs")
        fn = _load_isolated(mod_path, str(hook.get("function")))
        inputs = [c for c in hook.get("inputs", []) if c in rows.columns]
        res = fn(rows[["ticker"] + inputs].copy())
    except Exception as exc:                                 # noqa: BLE001 - a failing rule never stops the run
        return _empty(tickers, f"rule {rid}: hook failed ({type(exc).__name__})")
    out = _empty(tickers, f"rule {rid} informational (not sized)")
    rhash = hashlib.sha256(json.dumps(rule, sort_keys=True).encode()).hexdigest()[:16]
    prom = {}
    try:
        if promotion_path and Path(promotion_path).exists():
            prom = json.loads(Path(promotion_path).read_text())
    except (OSError, ValueError):
        prom = {}
    sized = prom.get("status") == "promoted" and bool(hook.get("sizing_function"))
    size_fn = None
    if sized:
        try:
            size_fn = _load_isolated(mod_path, str(hook["sizing_function"]))
        except Exception:                                    # noqa: BLE001
            size_fn = None
    for tk in tickers:
        r = (res or {}).get(tk) if isinstance(res, dict) else None
        if not isinstance(r, dict) or r.get("F") not in ("buy", "no"):
            continue
        out.loc[tk, ["rule_F", "rule_tp", "rule_stop", "rule_hold", "rule_id", "rule_hash"]] = [
            r["F"], r.get("tp", ""), r.get("stop", ""), r.get("hold", ""), rid, rhash]
        if size_fn is not None:
            try:
                out.loc[tk, "rule_size"] = size_fn(rows[rows["ticker"] == tk].copy())
                out.loc[tk, "rule_status"] = f"rule {rid} sized"
            except Exception:                                # noqa: BLE001
                pass
    _ = run_ctx
    return out
