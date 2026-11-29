"""End-to-end checks of model 2's prospective read on a synthetic 400-session future.

    PYTHONPATH=<clone>/src python research/trading/e2e_prospective.py SCENARIO OUTDIR

Run it against a clone whose tree is committed and clean (the read refuses otherwise), with
the clone's data/raw holding the real raw files. Every write goes to OUTDIR/SCENARIO. The
real raw files are only read: each is symlinked into OUTDIR/SCENARIO/raw, except the two live
caches, the archive, the firings log, the marker and the read-time earnings calendar, which
are synthetic. The scratch declaration is not committed, so its hash check is redirected; the
read's code is otherwise the committed code. It prints a JSON summary (or the refusals).

Scenarios:
  normal    : 403 future sessions; one name (SNDK) purged from both final pulls but held by the
              archive, seeded from a pull made after the sample.
  closure   : as normal, minus 2027-06-08 in both datasets, declared with --closed.
  noreason  : that closure without a reason refuses, and left undeclared it refuses too.
  nocal     : no earnings calendar: refuses before the marker; --without-calendar proceeds.
  vwclosure : as closure, but an earlier pull served a flat placeholder on 2027-06-08 for every
              name in both caches (archived), withdrawn since. The declared closure reads as closure.
  vwundecl  : the same, undeclared: refused (the session comes only from the archive); then
              declared, it reads as closure.
  vwholiday : an earlier pull served a placeholder for every name on 2027-11-25 (Thanksgiving);
              never archived, so the read is normal's.
  vgap      : the vendor dropped the real session 2027-08-02 for every name in both final pulls; the
              archive holds it. Refused until declared --held; then the read is normal's.
  holrow    : the final trade cache carries closes-only rows on 2027-07-05 (a holiday) for every name;
              the loader drops them, so the read is normal's.
  corrected : the final live pull corrects one raw close and one low inside the November 2026 overlap.
  adj2      : the final live pull corrects two adjacent INTC bars and moves IBM's ex-date by two
              sessions inside the overlap. The read aligns at the junction and is normal's.
  exits     : 14 names leave the market during the sample (absent from the final pulls; the archive
              holds them through their last session). Refused undeclared (too few names); declared
              with --exited, the read completes.
  checkout  : normal, then the read's outputs are removed (the declared checkout); the read record
              and its copy keep live and the counts right; a re-read with a post-read firing passes.
"""
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

SCEN = sys.argv[1]
SCR = Path(sys.argv[2]).resolve() / SCEN
RAWS = SCR / "raw"
PURGED = "SNDK"
SHUT = pd.Timestamp("2027-06-08")
GAP = pd.Timestamp("2027-08-02")
REASON = "synthetic, for the end-to-end check"


def exit_names(universe):
    return [t for t in sorted(universe.tickers()) if t != PURGED][:14]


def build():
    from fearsignal import archive, universe
    from fearsignal.trading import prospective as P, protocol
    if SCR.exists():
        shutil.rmtree(SCR)
    RAWS.mkdir(parents=True)
    REAL = protocol.RAW
    skip = ("live.parquet", "trade_ohlcv_live.parquet", "nd_monitor_firings.jsonl",
            "prospective_read_marker.jsonl", "earnings_calendar_prospective.json")
    for f in REAL.iterdir():
        if f.is_file() and f.name not in skip:
            os.symlink(f, RAWS / f.name)
    rng = np.random.default_rng(7)
    fut = P.exchange_sessions(pd.Timestamp("2026-11-27"), P.N_SESSIONS + 3)
    live = pd.read_parquet(REAL / "live.parquet")
    trade = pd.read_parquet(REAL / "trade_ohlcv.parquet")
    trade["date"] = pd.to_datetime(trade["date"])
    hist = trade[trade["date"] >= "2024-01-01"].sort_values(["ticker", "date"])
    lr = hist.groupby("ticker")["adj_close"].apply(lambda s: np.diff(np.log(s.dropna().to_numpy())))
    lrows, trows = [], []
    for tk, g in live.groupby("ticker"):
        pool = lr.get(tk)
        if pool is None or len(pool) < 50:
            pool = np.concatenate(lr.to_list())
        r = rng.choice(pool, size=len(fut))
        path_l = float(g.sort_values("date")["close"].iloc[-1]) * np.exp(np.cumsum(r))
        lo = path_l * np.exp(-np.abs(rng.normal(0, 0.01, len(fut))))
        lrows.append(pd.DataFrame({"date": fut, "ticker": tk, "adj_close": path_l, "close": path_l, "low": lo}))
        tg = trade[trade["ticker"] == tk].sort_values("date")
        c0, a0 = float(tg["close"].iloc[-1]), float(tg["adj_close"].iloc[-1])
        vol = float(tg["volume"].tail(250).median())
        cl = c0 * np.exp(np.cumsum(r))
        prev = np.concatenate([[c0], cl[:-1]])
        op = prev * np.exp(0.7 * r + rng.normal(0, 0.003, len(fut)))
        hi = np.maximum(op, cl) * (1 + np.abs(rng.normal(0, 0.005, len(fut))))
        lw = np.minimum(op, cl) * (1 - np.abs(rng.normal(0, 0.005, len(fut))))
        trows.append(pd.DataFrame({"date": fut, "open": op, "high": hi, "low": lw, "close": cl,
                                   "adj_close": a0 * np.exp(np.cumsum(r)), "volume": vol, "ticker": tk}))
    newlive = pd.concat([live] + lrows, ignore_index=True)
    newlive["date"] = pd.to_datetime(newlive["date"]).astype("datetime64[ms]")
    newtrade = pd.concat([trade] + trows, ignore_index=True)[trade.columns]
    newtrade["date"] = pd.to_datetime(newtrade["date"]).astype("datetime64[ms]")
    if SCEN == "exits":                                # each name's bars end on its last session
        for i, tk in enumerate(exit_names(universe)):
            last = fut[30 + 25 * i]
            newlive = newlive[~((newlive["ticker"] == tk) & (newlive["date"] > last))]
            newtrade = newtrade[~((newtrade["ticker"] == tk) & (newtrade["date"] > last))]
    seed_l, seed_t = newlive, newtrade
    if SCEN in ("closure", "noreason", "vwclosure", "vwundecl"):
        newlive = newlive[newlive["date"] != SHUT]
        newtrade = newtrade[newtrade["date"] != SHUT]
        seed_l, seed_t = newlive, newtrade
    if SCEN in ("vwclosure", "vwundecl", "vwholiday"):  # an earlier pull's flat placeholder for every name
        day = SHUT if SCEN != "vwholiday" else pd.Timestamp("2027-11-25")
        prev = day - pd.offsets.BDay(1)
        ph_l = newlive[newlive["date"] == prev].assign(date=day)
        ph_t = newtrade[newtrade["date"] == prev].assign(date=day, volume=0.0)
        ph_t = ph_t.assign(open=ph_t["close"], high=ph_t["close"], low=ph_t["close"])
        seed_l = pd.concat([newlive, ph_l], ignore_index=True)
        seed_t = pd.concat([newtrade, ph_t], ignore_index=True)
    archive.ARCHIVE = RAWS / "archive"
    when = pd.Timestamp("2028-07-10 12:00", tz="UTC")  # the seed pull was made after the sample
    archive.update(seed_l, "live", pulled_utc=when)
    archive.update(seed_t, "trade", pulled_utc=when)
    if SCEN == "vgap":                                 # the vendor drops a real session for every name
        newlive = newlive[newlive["date"] != GAP]
        newtrade = newtrade[newtrade["date"] != GAP]
    if SCEN == "exits":                                # the final pulls no longer serve the names at all
        gone = exit_names(universe)
        newlive = newlive[~newlive["ticker"].isin(gone)]
        newtrade = newtrade[~newtrade["ticker"].isin(gone)]
    if SCEN == "corrected":                            # one corrected close and one corrected low
        for tk, day, cols in (("INTC", "2026-11-10", ["close", "adj_close"]), ("SOUN", "2026-11-12", ["low"])):
            m = (newlive["ticker"] == tk) & (newlive["date"] == pd.Timestamp(day))
            assert m.sum() == 1, (tk, day)
            newlive.loc[m, cols] = newlive.loc[m, cols] + 0.01
    if SCEN == "adj2":                                 # two adjacent corrected bars, an ex-date moved two sessions
        for day in ("2026-11-10", "2026-11-11"):
            m = (newlive["ticker"] == "INTC") & (newlive["date"] == pd.Timestamp(day))
            newlive.loc[m, ["close", "adj_close", "low"]] = newlive.loc[m, ["close", "adj_close", "low"]] + 0.01
            m = (newlive["ticker"] == "IBM") & (newlive["date"] == pd.Timestamp(day))
            newlive.loc[m, "adj_close"] = newlive.loc[m, "adj_close"] * (1 - 0.00687)
    if SCEN == "holrow":                               # closes-only vendor rows on a holiday
        hol = pd.Timestamp("2027-07-05")
        prev = newtrade[newtrade["date"] == pd.Timestamp("2027-07-02")].assign(date=hol)
        prev[["open", "high", "low"]] = np.nan
        newtrade = pd.concat([newtrade, prev], ignore_index=True)
    newlive[newlive["ticker"] != PURGED].to_parquet(RAWS / "live.parquet", index=False)
    newtrade[newtrade["ticker"] != PURGED].to_parquet(RAWS / "trade_ohlcv_live.parquet", index=False)
    cal = json.loads((REAL / "earnings_calendar.json").read_text())
    rows = list(cal["rows"])
    for k in (1, 2):
        for r0 in cal["rows"]:
            r1 = json.loads(json.dumps(r0))
            r1["report"]["date"] = str((pd.Timestamp(r0["report"]["date"]) + pd.Timedelta(days=364 * k)).date())
            r1["year"] = (r0.get("year") or 0) + k
            rows.append(r1)
    wins = [str(m.start_time.date()) for m in pd.period_range("2023-11", "2028-07", freq="M")]
    (RAWS / "earnings_calendar_prospective.json").write_text(json.dumps(
        {"fetched_utc": "2028-07-10T12:00:00Z", "windows": wins, "rows": rows}))
    return fut


def redirect():
    from fearsignal import archive, data, frozen
    from fearsignal.trading import market_data, prospective as P, protocol
    data.RAW = RAWS
    protocol.RAW = RAWS
    archive.ARCHIVE = RAWS / "archive"
    market_data.LIVE_PATH = RAWS / "trade_ohlcv_live.parquet"
    P.OUT = SCR / "out"
    P.RUNLOG = P.OUT / "RUNLOG.md"
    P.MARKER = RAWS / "prospective_read_marker.jsonl"
    P.MONITOR_LOG = RAWS / "nd_monitor_firings.jsonl"
    P.EARNINGS_SAMPLE = RAWS / "earnings_calendar_prospective.json"
    P.READ_LOCK = RAWS / "prospective_read.lock"
    P.READ_INPUTS = RAWS / "prospective_reads"
    real_wj = protocol.write_json

    def guarded(path, obj):
        assert str(path).startswith(str(SCR)), path
        return real_wj(path, obj)
    protocol.write_json = guarded
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=P.ROOT, capture_output=True, text=True).stdout.strip()
    P.DECL = SCR / "trading_prospective.json"
    P.DECL.write_text(json.dumps(P.declaration_record(head), indent=1))
    real_csh = frozen.committed_spec_hash
    check = lambda path=frozen.FROZEN_PATH: frozen.spec_hash(path) if Path(path) == P.DECL else real_csh(path)
    P.frozen = types.SimpleNamespace(**{k: getattr(frozen, k) for k in dir(frozen) if not k.startswith("__")})
    P.frozen.committed_spec_hash = check
    frozen.committed_spec_hash = check                 # live's own check of the declaration, redirected the same way
    return P


def refusal(P, **kw):
    from fearsignal.config import HoldoutLocked
    try:
        P.read(**kw)
        return "did not refuse"
    except HoldoutLocked as e:
        return f"refused: {e}"


def summary(P, res, kw):
    out = {k: res[k] for k in ("window", "last_countable_signal", "closed", "held", "exits", "decision")}
    out["P2_1"] = {"t": res["P2_1_ND1"]["gate_series"]["t"], "p": res["P2_1_ND1"]["p_one_sided"],
                   "n_events": res["P2_1_ND1"]["per_event"]["n_events"], "claimed": res["P2_1_ND1"]["claimed"]}
    out["P2_2"] = {k: res["P2_2_risk"][k] for k in ("diff_mean", "t", "p_one_sided", "claimed", "n_days")}
    out["monitor"] = {k: res["monitor_at_end"][k] for k in ("closed_events", "suspended", "demotions_counted",
                                                           "pending_review", "tier_effective")}
    out["data"] = res["data"]
    out["coverage_min"] = {k: v["names_per_session"]["min"] for k, v in res["coverage"].items()}
    out["n_sessions"] = len(res["sessions"])
    out["survivors"] = {k: (v.get("replicates") if isinstance(v, dict) and "replicates" in v else v)
                        for k, v in res["reported"]["v2_survivors"].items()}
    out["v1_off_RF"] = {k: res["reported"]["v1_off"]["RF"].get(k) for k in ("declared", "A1", "A2", "criteria_met")}
    out["files"] = sorted(str(p.relative_to(SCR)) for p in (SCR / "out").iterdir())
    out["copies"] = len(res["live_inputs_copy"])
    marker = [json.loads(x) for x in (RAWS / "prospective_read_marker.jsonl").read_text().splitlines()]
    out["marker_events"] = [m.get("event") for m in marker]
    rec = marker[-1]
    out["result_copy_matches"] = P._sha(P.ROOT / rec["copy"]) == rec["sha256"] == P._sha(SCR / "out" / rec["file"])

    def no_nan(c):
        raise ValueError(f"non-JSON constant {c}")
    json.loads((SCR / "out" / "read.json").read_text(), parse_constant=no_nan)   # strict JSON on disk
    out["second_read"] = refusal(P, **kw)[:140]
    return out


def main():
    fut = build()
    P = redirect()
    from fearsignal import universe
    if SCEN == "nocal":
        (RAWS / "earnings_calendar_prospective.json").unlink()
        print("NOCAL", refusal(P)[:220])
        print("NOCAL marker exists after refusal:", (RAWS / "prospective_read_marker.jsonl").exists())
        res = P.read(without_calendar=REASON)
        print("NOCAL with override: window", res["window"], "| stamp.without_calendar:", res["stamp"]["without_calendar"],
              "| survivors:", sorted({str(v) if isinstance(v, str) else "not_computable" if "not_computable" in v
                                      else "computed" for v in res["reported"]["v2_survivors"].values()}))
        return
    if SCEN == "noreason":
        print("NOREASON", refusal(P, closed=[str(SHUT.date())]))
        print("NO-CLOSURE", refusal(P)[:240])
        return
    pre = {}
    kw = {}
    if SCEN in ("closure", "vwclosure", "vwundecl"):
        if SCEN == "vwundecl":
            pre["undeclared"] = refusal(P)[:300]
        kw = {"closed": [str(SHUT.date())], "calendar_reason": REASON}
    if SCEN == "vgap":
        pre["undeclared"] = refusal(P)[:300]
        pre["wrong_held"] = refusal(P, held=["2027-08-03"], calendar_reason=REASON)[:200]
        kw = {"held": [str(GAP.date())], "calendar_reason": REASON}
    if SCEN == "exits":
        pre["undeclared"] = refusal(P)[:200]
        lasts = {tk: str(fut[30 + 25 * i].date()) for i, tk in enumerate(exit_names(universe))}
        bad = dict(lasts)
        bad[next(iter(bad))] = str(fut[29].date())
        pre["wrong_date"] = refusal(P, exited=[f"{t}={d}" for t, d in bad.items()], exit_reason=REASON)[:200]
        kw = {"exited": [f"{t}={d}" for t, d in lasts.items()], "exit_reason": REASON}
    res = P.read(**kw)
    out = {"before": pre} if pre else {}
    out.update(summary(P, res, kw))
    if SCEN == "checkout":
        from fearsignal.trading import live
        for f in (SCR / "out").iterdir():
            f.unlink()                                 # git checkout <declaration commit> removes them
        out["after_checkout_counts"] = P.counts_of_reads()
        nd = live._prospective_consequence({"tier": 1, "why": "adopted"})
        out["after_checkout_live_ND"] = {k: nd.get(k) for k in ("tier", "why")} | {
            "source": nd.get("prospective_read", {}).get("source")}
        P._append([json.dumps({"rule": "guard", "at_event": 25, "event": None, "after": res["last_countable_signal"],
                               "as_of": "2028-11-15", "logged_utc": "2028-11-15T22:00:00+00:00"})])
        r2 = P.read(rerun_reason="end-to-end: a re-read after the checkout", **kw)
        out["reread_same_P2_1_t"] = r2["P2_1_ND1"]["gate_series"]["t"] == out["P2_1"]["t"]
        out["marker_events_after_reread"] = [json.loads(x).get("event") for x in
                                             (RAWS / "prospective_read_marker.jsonl").read_text().splitlines()]
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
