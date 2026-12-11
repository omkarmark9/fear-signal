"""Production fit of the P model (PREREG_P.md section 7) for the live runs.

The selected candidate on 2022-01-03 .. 2026-11-27, on the 134 universe names plus SMH, SPY and QQQ
(section 8's convention: ETFs enter the panel as names without earnings; Amendment A2). A provisional fit
(any candidate, flagged as such in every live file) serves the live build until the confirmation reads.

  python -m research.edge.prodfit --kind garchx [--provisional]

Writes data/raw/edge/prod/prod_<kind>.pkl (the fit, pools, betas; git-ignored) and
research/edge/results/prod_<kind>.json (parameters, betas, long-run vols, file hash; committed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evalp, pmodel

ROOT = Path(__file__).resolve().parents[2]
PROD_DIR = ROOT / "data" / "raw" / "edge" / "prod"
RESULTS = Path(__file__).resolve().parent / "results"
ETFS = ["SMH", "SPY", "QQQ"]
PREREG_FILE = ROOT / "data" / "raw" / "edge" / "yahoo" / "daily_2021_20261210.parquet"


def universe() -> list:
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from fearsignal import universe as u
    return list(u.tickers())


def build(kind: str, provisional: bool) -> dict:
    names = universe() + ETFS
    d = data.apply_listing_start(data.load_daily(PREREG_FILE))
    d = d[d["date"] <= data.FIT_END]
    f = data.bar_features(d)
    spy = f[f.ticker == "SPY"].set_index("date")["r"]
    fu = f[f.ticker.isin(names)]
    p = pmodel.build_panel(fu, data.earnings_reaction_days(fu), names)
    t = time.time()
    yf = evalp.fit_year(p, kind, data.FIT_END, spy)
    PROD_DIR.mkdir(parents=True, exist_ok=True)
    fn = PROD_DIR / f"prod_{kind}.pkl"
    meta = {"kind": kind, "provisional": provisional, "fit_start": str(data.FIT_START.date()),
            "fit_end": str(data.FIT_END.date()), "names": names, "data_file": PREREG_FILE.name,
            "built_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    pickle.dump({"fit": yf, "meta": meta}, open(fn, "wb"))
    sha = hashlib.sha256(fn.read_bytes()).hexdigest()
    vp = yf.params
    out = dict(meta, sha256=sha, seconds=round(time.time() - t, 1),
               params={"a": vp.a, "g": vp.g, "b": vp.b, "rho": vp.rho, "phi": vp.phi, "loglik": vp.loglik,
                       "n_obs": vp.n_obs},
               long_run_vol_ann={n: round(float(np.sqrt(252 * vp.target[n])), 4) for n in names},
               beta={n: round(float(yf.beta[n]), 4) for n in names},
               pool_size={n: int(len(yf.pools.get(n, []))) for n in names})
    RESULTS.mkdir(exist_ok=True)
    json.dump(out, open(RESULTS / f"prod_{kind}.json", "w"), indent=1)
    return out


def load(kind: str | None = None) -> tuple:
    """(YearFit, meta, sha256) of the production fit; the newest prod_*.pkl when kind is None."""
    files = sorted(PROD_DIR.glob("prod_*.pkl"), key=lambda x: x.stat().st_mtime)
    if kind:
        files = [PROD_DIR / f"prod_{kind}.pkl"]
    if not files or not files[-1].exists():
        raise FileNotFoundError("no production fit; run python -m research.edge.prodfit --kind <kind>")
    fn = files[-1]
    obj = pickle.load(open(fn, "rb"))
    return obj["fit"], obj["meta"], hashlib.sha256(fn.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["gjr", "garchx", "cgarchx"])
    ap.add_argument("--provisional", action="store_true")
    a = ap.parse_args(argv)
    out = build(a.kind, a.provisional)
    print(json.dumps({k: out[k] for k in ("kind", "provisional", "params", "sha256", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
