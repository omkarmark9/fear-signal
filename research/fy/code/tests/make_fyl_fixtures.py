"""Robinhood-shaped fixtures with synthetic values (D3 6.1; LIVE_LETF.md 19.2 "fixtures").

Run once, outside the production windows, by a builder:

    /home/user/.venv-edge/bin/python -I research/fy/code/tests/make_fyl_fixtures.py [<source dir>]

The source is data/raw/letf/live/fixture_src/<stamp>/ (never committed): calls.jsonl, one record per real read-only
call made by the builder on 2026-12-18 at 09:04 UTC ({name, input, is_error, content, saved_copy?}), and the saved
file of the one result the harness wrote to disk. Each fixture keeps the call's keys, types, string formats (decimal
strings with the same number of places, ISO times with the same zone suffix), list lengths and envelope (inline text,
the saved-file notice plus the saved file, or a tool error). Values are synthetic: prices from a seeded random walk,
random volumes, dates moved 364 days (52 weeks) later, free text replaced (the guide text is kept). Fractions of
seconds are cut to at most 7 digits and money and share counts to at most 7 integer digits, so no fixture holds a
digit string of 8 or more characters. The saved file's path is the placeholder {SAVED}.

Checks (also run by test_fyl_rh.py): no numeric value of the source survives, no key outside the source's key set,
no digit string of 8 or more characters.

Derived fixtures (LIVE_LETF.md 21 A1, P1): the harness also hands a large result over as `<persisted-output>` /
"Output too large (N KB). Full output saved to: <path>" plus a preview of the first 2 KB (seen live on 2026-12-18 on a
91 KB fundamentals result). `derive_persisted` writes that envelope around the payload of fixtures 1 (historicals,
saved) and 9 (fundamentals, inline) as rh_12 and rh_13; the preview is a cut of the payload and so is not JSON. It
reads no source (`python make_fyl_fixtures.py --derived`).

The source holds recent Robinhood results, so every read of it (this script; the opt-in source check of
test_fyl_rh.py, FYL_FIXTURE_SOURCE_CHECK=1) first appends one line to research/fy/results/live_state_reads.jsonl
(log_source_read). Nothing is computed from its values: they are replaced, and compared for equality only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures" / "fyl"
REPO = HERE.parents[3]
SRC_ROOT = REPO / "data" / "raw" / "letf" / "live" / "fixture_src"
SHIFT_DAYS = 364
PLACEHOLDER = "{SAVED}"

_DEC = re.compile(r"^-?\d+(\.\d+)?$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DT = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
DIGITS8 = re.compile(r"(?<![0-9A-Za-z])\d{8,}(?![0-9A-Za-z])")
KEEP_TEXT = {"guide", "message", "closes_error", "state", "bounds", "interval", "session", "source", "timing",
             "distribution_frequency", "financial_status_indicator", "symbol", "instrument_id", "id", "name",
             "description_index"}
SYNTH_TEXT = {"description", "ceo", "headquarters_city", "headquarters_state", "sector", "industry",
              "financial_status_description"}
PRICE_KEYS = {"open_price", "close_price", "high_price", "low_price", "open_value", "close_value", "high_value",
              "low_value", "last_trade_price", "last_non_reg_trade_price", "adjusted_previous_close",
              "previous_close", "bid_price", "ask_price", "price", "value", "open", "high", "low", "high_52_weeks",
              "low_52_weeks"}


def shift_date(s: str) -> str:
    return str((pd.Timestamp(s) + pd.Timedelta(days=SHIFT_DAYS)).date())


def norm_num(s) -> str:
    s = str(s).lstrip("-")
    return s.rstrip("0").rstrip(".") if "." in s else s


class Synth:
    def __init__(self, seed: int, avoid: set | None = None):
        self.rng = np.random.default_rng([20261218, seed])
        self.level: dict = {}
        self.avoid = avoid or set()

    def _free(self, s: str, step: float, places: int) -> str:
        """Nudge a synthetic number until it equals no numeric value of the source."""
        v = float(s)
        while norm_num(s) in self.avoid:
            v += step
            s = f"{v:.{places}f}"
        return s

    def dec(self, src: str, value: float | None = None, lo=1.0, hi=99.0) -> str:
        places = len(src.split(".")[1]) if "." in src else 0
        intd = len(src.lstrip("-").split(".")[0])
        v = float(self.rng.uniform(lo, hi)) if value is None else value
        cap = 10 ** min(max(intd, 1), 7) - 1
        v = min(abs(v), cap)
        return self._free(f"{v:.{places}f}", 10.0 ** -places if places else 1.0, places)

    def big(self, src: str) -> str:
        """Share counts, market caps and volumes: the source's places, at most 7 integer digits."""
        places = len(src.split(".")[1]) if "." in src else 0
        intd = min(max(len(src.split(".")[0]), 2), 7)
        v = float(self.rng.uniform(10 ** (intd - 1), 10 ** intd - 1))
        return self._free(f"{v:.{places}f}", 1.0, places)

    def time(self, s: str) -> str:
        m = _DT.match(s)
        frac = m.group(3) or ""
        if frac:
            n = min(len(frac) - 1, 7)
            frac = "." + "".join(str(int(x)) for x in self.rng.integers(0, 10, n))
        return f"{shift_date(m.group(1))}T{m.group(2)}{frac}{m.group(4)}"

    def bar(self, b: dict, sym: str, suffix: str) -> dict:
        p = self.level.get(sym, float(self.rng.uniform(10, 90)))
        o = p * (1 + self.rng.normal(0, 0.01))
        c = p * (1 + self.rng.normal(0, 0.02))
        h = max(o, c) * (1 + abs(self.rng.normal(0, 0.01)))
        lo = min(o, c) * (1 - abs(self.rng.normal(0, 0.01)))
        self.level[sym] = c
        out = {}
        vals = {"open": o, "close": c, "high": h, "low": lo}
        for k, v in b.items():
            base = k.replace(suffix, "")
            if base in vals and isinstance(v, str) and _DEC.match(v):
                out[k] = self.dec(v, vals[base])
            else:
                out[k] = self.walk(v, k, sym)
        return out

    def walk(self, o, key: str | None = None, sym: str | None = None):
        if isinstance(o, dict):
            sym = o.get("symbol", sym)
            if any(k in o for k in ("open_price", "close_price")):
                return self.bar(o, sym, "_price")
            if any(k in o for k in ("open_value", "close_value")):
                return self.bar(o, sym, "_value")
            if key == "indexes" or ("id" in o and "name" in o):
                return {k: (v if k in ("id", "symbol", "name", "description", "state") else self.walk(v, k, sym))
                        for k, v in o.items()}
            return {k: self.walk(v, k, sym) for k, v in o.items()}
        if isinstance(o, list):
            return [self.walk(v, key, sym) for v in o]
        if isinstance(o, bool) or o is None:
            return o
        if isinstance(o, int):
            if key == "year":
                return o + 1
            if key == "quarter":
                return o
            n = min(len(str(abs(o))), 7)
            v = int(self.rng.integers(10 ** (n - 1), 10 ** n)) if n > 1 else int(self.rng.integers(0, 10))
            while str(v) in self.avoid:
                v += 1
            return v
        if isinstance(o, float):
            return float(np.round(self.rng.uniform(1, 99), 4))
        if isinstance(o, str):
            if key == "guide" or key in KEEP_TEXT:
                return o
            if _DT.match(o):
                return self.time(o)
            if _DATE.match(o):
                return shift_date(o)
            if _DEC.match(o):
                if key in PRICE_KEYS:
                    return self.dec(o, None, 5.0, 95.0)
                if key in ("volume", "overnight_volume", "average_volume", "average_volume_2_weeks",
                           "average_volume_30_days", "market_cap", "shares_outstanding", "float"):
                    return self.big(o)
                return self.dec(o, None, 0.01, 9.9)
            if key in SYNTH_TEXT:
                return f"synthetic {key}"
            return o
        return o


# --------------------------------------------------------------------------- checks

def keys_of(o, acc=None) -> set:
    acc = set() if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k)
            keys_of(v, acc)
    elif isinstance(o, list):
        for v in o:
            keys_of(v, acc)
    return acc


def numeric_leaves(o, acc=None, key=None) -> set:
    """Numeric leaf values with at least 3 significant digits (dates and times excluded), as normalised strings."""
    acc = set() if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            if k not in ("guide", "year", "quarter"):
                numeric_leaves(v, acc, k)
    elif isinstance(o, list):
        for v in o:
            numeric_leaves(v, acc, key)
    elif isinstance(o, bool) or o is None:
        pass
    elif isinstance(o, (int, float)) or (isinstance(o, str) and _DEC.match(o)):
        s = str(o).lstrip("-")
        sig = s.replace(".", "").lstrip("0")
        if len(sig.rstrip("0")) >= 3:
            acc.add(s.rstrip("0").rstrip(".") if "." in s else s)
    return acc


def problems(src_payloads: list, fix_payloads: list, fix_texts: list[str]) -> list[str]:
    out = []
    src_keys, src_nums = set(), set()
    for p in src_payloads:
        keys_of(p, src_keys)
        numeric_leaves(p, src_nums)
    for i, (p, t) in enumerate(zip(fix_payloads, fix_texts)):
        extra = keys_of(p) - src_keys
        if extra:
            out.append(f"fixture {i}: keys outside the source: {sorted(extra)[:5]}")
        same = numeric_leaves(p) & src_nums
        if same:
            out.append(f"fixture {i}: numeric values of the source survive: {sorted(same)[:5]}")
    for i, t in enumerate(fix_texts):
        m = DIGITS8.search(t)
        if m:
            out.append(f"fixture text {i}: digit string of 8 or more: {m.group(0)}")
    return out


# --------------------------------------------------------------------------- build

def _payload_of(rec: dict, src_dir: Path):
    if rec.get("is_error"):
        return None
    c = rec["content"]
    try:
        return json.loads(c)
    except json.JSONDecodeError:
        return json.loads((src_dir / rec["saved_copy"]).read_text())


def build(src_dir: Path, out: Path = OUT, seed: int = 0) -> list[Path]:
    recs = [json.loads(x) for x in (src_dir / "calls.jsonl").read_text().splitlines() if x.strip()]
    avoid: set = set()
    for r in recs:
        if not r.get("is_error"):
            numeric_leaves(_payload_of(r, src_dir), avoid)
    for attempt in range(50):
        syn = Synth(seed + attempt, avoid)
        fixes, texts, srcs = [], [], []
        for i, r in enumerate(recs):
            name = r["name"].split("__")[-1]
            fx = {"index": i, "tool": name, "input": r["input"], "is_error": bool(r.get("is_error"))}
            if fx["tool"].endswith("historicals"):
                fx["input"] = {k: (shift_date(v) if k in ("start_time", "end_time") else v)
                               for k, v in r["input"].items()}
            if name == "get_earnings_calendar":
                fx["input"] = {k: (shift_date(v) if k == "start_date" else v) for k, v in r["input"].items()}
            if r.get("is_error"):
                fx.update({"envelope": "error", "content": r["content"], "saved_text": None})
                fixes.append(fx)
                texts.append(json.dumps(fx))
                continue
            pay = _payload_of(r, src_dir)
            srcs.append(pay)
            spay = syn.walk(pay)
            text = json.dumps(spay, separators=(",", ":"), ensure_ascii=False)
            if r.get("saved_copy"):
                notice = r["content"]
                notice = re.sub(r"/root/\S+?\.txt", PLACEHOLDER, notice)
                notice = re.sub(r"result \([\d,]+ characters\)", f"result ({len(text):,} characters)", notice)
                fx.update({"envelope": "saved", "content": notice, "saved_text": text})
            else:
                fx.update({"envelope": "inline", "content": text, "saved_text": None})
            fx["payload_sha"] = __import__("hashlib").sha256(text.encode()).hexdigest()
            fixes.append(fx)
            texts.append(json.dumps(fx))
        pays = [json.loads(f["saved_text"] or f["content"]) for f in fixes if f["envelope"] != "error"]
        bad = problems(srcs, pays, texts)
        if not bad:
            break
    else:
        raise SystemExit("could not build clean fixtures: " + "; ".join(bad[:3]))
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in fixes:
        p = out / f"rh_{f['index']:02d}_{f['tool']}_{f['envelope']}.json"
        p.write_text(json.dumps(f, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        paths.append(p)
    (out / "MANIFEST.json").write_text(json.dumps({
        "made_by": "research/fy/code/tests/make_fyl_fixtures.py", "source_stamp": src_dir.name,
        "seed": seed + attempt, "shift_days": SHIFT_DAYS, "files": sorted(p.name for p in paths),
        "note": "real result shapes of seven read-only Robinhood tools with synthetic values; no account data"},
        indent=1, sort_keys=True) + "\n")
    return paths


def load_fixtures(out: Path = OUT) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(out.glob("rh_*.json"))]


PERSISTED_HEAD = "<persisted-output>\nOutput too large ({kb}KB). Full output saved to: "
PERSISTED_TAIL = "\n\nPreview (first 2KB):\n{preview}\n...\n</persisted-output>"
DERIVED_FROM = (1, 9)                     # the saved historicals and the fundamentals fixture


def persisted_envelope(text: str, preview: str | None = None) -> str:
    """The persisted-output notice for a payload ``text`` (the path is the placeholder)."""
    kb = f"{len(text.encode()) / 1024:.1f}"
    pv = text[:2048] if preview is None else preview
    return (PERSISTED_HEAD.replace("{kb}", kb) + PLACEHOLDER + PERSISTED_TAIL.replace("{preview}", pv))


def derive_persisted(out: Path = OUT) -> list[Path]:
    """rh_12, rh_13: fixtures 1 and 9 behind the persisted-output envelope (no source is read)."""
    base = {f["index"]: f for f in load_fixtures(out) if f["envelope"] != "persisted"}
    paths = []
    for j, i in enumerate(DERIVED_FROM):
        fx = base[i]
        text = fx["saved_text"] or fx["content"]
        new = {k: v for k, v in fx.items() if k not in ("content", "saved_text", "envelope", "index")}
        new.update({"index": max(base) + 1 + j, "envelope": "persisted", "derived_from": i,
                    "content": persisted_envelope(text), "saved_text": text})
        p = out / f"rh_{new['index']:02d}_{new['tool']}_persisted.json"
        p.write_text(json.dumps(new, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        paths.append(p)
    man = json.loads((out / "MANIFEST.json").read_text())
    man["derived"] = sorted(p.name for p in paths)
    man["derived_note"] = "persisted-output envelope around fixtures 1 and 9 (derive_persisted; no source read)"
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return paths


STATE_LOG = REPO / "research" / "fy" / "results" / "live_state_reads.jsonl"
_BAR_OR_QUOTE_DAY = re.compile(r'(?:begins_at|updated_at)\\*"\s*:\s*\\*"(\d{4}-\d{2}-\d{2})')


def source_entries(src_dir: Path) -> list[list]:
    """[file, first, last, n, sha8] per source file, as the runner logs its reads: first and last are the earliest
    and latest bar or quote date in the file, n its calls (calls.jsonl) or bars (a saved result)."""
    out = []
    for f in sorted((x for x in src_dir.iterdir() if x.is_file()), key=lambda x: (x.name != "calls.jsonl", x.name)):
        b = f.read_bytes()
        t = b.decode("utf-8", "replace")
        days = _BAR_OR_QUOTE_DAY.findall(t)
        n = sum(1 for x in t.splitlines() if x.strip()) if f.name == "calls.jsonl" else t.count("begins_at")
        rel = f.relative_to(REPO).as_posix() if f.is_relative_to(REPO) else str(f)
        rel = re.sub(r"(saved_mcp-Robinhood-[a-z_]+)-[A-Za-z0-9]+(\.txt)$", r"\1-*\2", rel)   # the harness's file id
        out.append([rel, min(days) if days else None, max(days) if days else None, n,
                    __import__("hashlib").sha256(b).hexdigest()[:8]])
    return out


def log_source_read(src_dir: Path, reader: str, purpose: str, log: Path = STATE_LOG) -> dict:
    """Append one line for a read of the source (O_APPEND under an exclusive flock, then fsync), before any use."""
    import fcntl
    import hashlib
    import os
    from datetime import datetime, timezone
    line = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "run_id": None, "reader": reader,
            "code_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8], "purpose": purpose,
            "cap_sessions": None, "files": source_entries(src_dir), "computed": "nothing from the values"}
    log.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(log), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.write(fd, (json.dumps(line, sort_keys=True) + "\n").encode())
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    return line


def latest_source() -> Path | None:
    if not SRC_ROOT.exists():
        return None
    ds = sorted(p for p in SRC_ROOT.iterdir() if (p / "calls.jsonl").exists())
    return ds[-1] if ds else None


if __name__ == "__main__":
    if sys.argv[1:] == ["--derived"]:
        for p in derive_persisted():
            print(p.relative_to(REPO))
        raise SystemExit(0)
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_source()
    if src is None:
        raise SystemExit("no source under data/raw/letf/live/fixture_src/")
    log_source_read(src, "tests/make_fyl_fixtures.py (by hand)",
                    "fixture build: every value of the raw Robinhood copies replaced by a synthetic one")
    for p in build(src) + derive_persisted():
        print(p.relative_to(REPO))
