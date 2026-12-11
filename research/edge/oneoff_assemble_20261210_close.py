"""One-off (Amendment A7), run once on 2026-12-11 ~01:50 ET: assemble data/raw/edge/chains/2026-12-10_close, the
closing-quote snapshot the 2026-12-11 am run replays, from chain archives that development runs fetched on the
evening of 2026-12-10, because the snapshot job (snapshot.py) did not exist yet. Rule: chain files fetched between
16:15 ET on t0 and 09:25 ET on the next day (options do not trade in between, so they hold t0's closing quotes or
blanked ones); for each needed expiry (snapshot.needed_expiries) the first archive in SOURCES holding it is used;
files are copied unchanged; the completion record names the sources and the assembly time. Dry run unless --write.
  python -m research.edge.oneoff_assemble_20261210_close [--write]"""
import json, shutil, sys
from pathlib import Path
import pandas as pd
from research.edge import live, snapshot, livedata

WRITE = "--write" in sys.argv
t0 = pd.Timestamp("2026-12-10")
now = live.ny_now()
CH = live.CHAIN_DIR
SOURCES = [CH / "2026-12-10_am_full1", CH / "2026-12-10_am_wrap1", CH / "2026-12-10_am_rehearse",
           live.RAW / "events" / "2026-12-11_am" / "chains"]
SOURCES = [s for s in SOURCES if s is not None]
CUT_LO, CUT_HI = pd.Timestamp("2026-12-10 16:15"), pd.Timestamp("2026-12-11 09:25")


def lab(p):
    return str(p.relative_to(live.RAW))


def nbid(f):
    t = pd.read_parquet(f)
    return int((pd.to_numeric(t.get("bid"), errors="coerce") > 0).sum())


rows, ev_reacts, info = snapshot.plan_targets(t0, now)
fut = livedata.sessions_after(t0, 140)
todo = sorted(set(rows) | set(ev_reacts))
dest = snapshot.snapshot_dir(t0)
report, per, no_bids, missing = {}, {}, [], {}
fetched_any = []
for nm in todo:
    metas = []
    for src in SOURCES:
        m = src / f"{nm}_meta.json"
        if m.exists():
            meta = json.load(open(m))
            if CUT_LO <= pd.Timestamp(meta["fetched"]) <= CUT_HI:
                metas.append((src, meta))
    if not metas:
        report[nm] = "no evening archive"
        continue
    exps = sorted({pd.Timestamp(e) for _, meta in metas for e in meta["expiries"]})
    need = snapshot.needed_expiries(nm, exps, rows, ev_reacts, fut)
    by_exp, nb, miss = {}, 0, []
    for e in need:
        for src, meta in metas:
            fc, fp = src / f"{nm}_{e:%Y%m%d}_C.parquet", src / f"{nm}_{e:%Y%m%d}_P.parquet"
            if fc.exists() and fp.exists():
                by_exp[e] = (src, meta)
                nb += nbid(fc) + nbid(fp)
                break
        else:
            miss.append(f"{e:%Y-%m-%d}")
    if not by_exp:
        report[nm] = f"no needed expiry archived (needed {[f'{e:%m%d}' for e in need]})"
        continue
    per[nm] = nb
    if nb < snapshot.MIN_BID_QUOTES:
        no_bids.append(nm)
    if miss:
        missing[nm] = miss
    src0, meta0 = by_exp[min(by_exp)]
    fetched = {f"{e:%Y-%m-%d}": f"{m['fetched']} ({lab(s)})" for e, (s, m) in by_exp.items()}
    fetched_any += [m["fetched"] for _, (s, m) in by_exp.items()]
    report[nm] = f"{sorted({s.name for s, _ in by_exp.values()})} @ {min(m['fetched'] for _, m in by_exp.values())} ({len(by_exp)}/{len(need)} expiries, {nb} bids)"
    if WRITE:
        dest.mkdir(parents=True, exist_ok=True)
        for e, (src, _) in by_exp.items():
            for sd in "CP":
                shutil.copy2(src / f"{nm}_{e:%Y%m%d}_{sd}.parquet", dest / f"{nm}_{e:%Y%m%d}_{sd}.parquet")
        out = dict(meta0)
        out.update(expiries=[f"{e:%Y-%m-%d}" for e in exps], fetched=min(m["fetched"] for _, m in by_exp.values()),
                   source=f"close_snapshot:{dest.name} (assembled)", saved=sorted(fetched), fetched_by_expiry=fetched,
                   missing_expiries=miss, quotes_with_bid=nb)
        json.dump(out, open(dest / f"{nm}_meta.json", "w"), default=str)
n_ok = sum(1 for nm in todo if nm in per and nm not in no_bids)
used = [lab(s) for s in SOURCES]
fts = sorted(fetched_any)
rec = {"t0": "2026-12-10", "started_ny": fts[0] if fts else None, "finished_ny": fts[-1] if fts else None,
       "assembled": True, "assembled_ny": f"{now:%Y-%m-%d %H:%M:%S}",
       "assembled_from": used, "assembly_rule": "chain files fetched between 16:15 ET on t0 and 09:25 ET on the next day (options do not "
       "trade in between, so quotes are t0's closing ones or blanked); the first archive holding an expiry is used; "
       "files are copied unchanged; needed expiries no archive holds are listed in missing_expiries",
       "missing_expiries": missing,
       "n_names": len(todo), "n_ok": n_ok, "ok_share": round(n_ok / max(len(todo), 1), 4),
       "no_bids": no_bids, "errors": {k: v for k, v in report.items() if " @ " not in v},
       "n_files": None, "plan": info}
print(json.dumps({k: v for k, v in rec.items() if k != "plan"}, indent=1, default=str))
print("missing (names):", len(missing), dict(list(missing.items())[:6]))
print("sample:", {k: report[k] for k in ["MU", "ORCL", "TGTX", "SMH", "AAOI", "NVDA"] if k in report})
if WRITE:
    rec["n_files"] = len(list(dest.glob("*_C.parquet")))
    tmp = dest / "_complete.json.tmp"
    json.dump(rec, open(tmp, "w"), indent=1, default=str)
    tmp.replace(dest / "_complete.json")
    print("written", dest, rec["n_files"], "call files;", snapshot.usable(t0))
