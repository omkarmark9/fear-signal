"""Export compact samples of the ANT paths for the interactive path graph.

Writes results/ant/graph/graph_data.json: node dates; two path sets of M paths each, P (real-world model) and Q
(market-consistent: the Q-base resampled by its chain-repricing, martingale-constrained weights); for each, stock,
ANUU and ANDD at each node (quantised log values), the first session a +20% GTC target and a -15% closing stop are
hit; the Dec 14 option quotes at the node expiries; the player cards (player_cards.json).
No account data. Run with: python -I graph_export.py [M]
"""
from __future__ import annotations

import base64
import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

OUT = C.RES / "ant"
G = OUT / "graph"
G.mkdir(parents=True, exist_ok=True)
M = int(sys.argv[1]) if len(sys.argv) > 1 else 5000

Z = np.load(OUT / "ant_paths.npz")
close, high, opn = (Z[k].astype(np.float64) for k in ("close", "high", "open"))
dates = pd.DatetimeIndex(Z["dates"])
ZQ = np.load(OUT / "ant_qpaths.npz")
closeq, highq, opnq = (ZQ[k].astype(np.float64) for k in ("close", "high", "open"))
assert (pd.DatetimeIndex(ZQ["dates"]) == dates).all()
wqb_all = np.load(OUT / "ant_qbase_weights.npy").astype(np.float64)
pm = json.loads((OUT / "ant_pmodel.json").read_text())
N = close.shape[0]
S0, R, BORROW = 123.21, 0.039, 0.003
lc = json.loads((C.RES / "tier1" / "letf_check.json").read_text())
COST = {2.0: lc["fit L=+2"]["median_cost_annual"], -2.0: lc["fit L=-2"]["median_cost_annual"]}

NODES = [
    ("2026-12-15", "Unlock 1", "303M shares unlock at 6:00 AM (174M A + 129M N)"),
    ("2026-12-18", "Index close", "Nasdaq-100 and FTSE buy at the close; quarterly options expiry"),
    ("2026-12-21", "In the index", "First session in the Nasdaq-100"),
    ("2026-12-31", "Year end", "Last session of 2026; holders with gains can defer sales to January"),
    ("2027-01-05", "Unlock 2", "303M shares unlock at 6:00 AM"),
    ("2027-01-15", "Jan expiry", "Monthly options expiry"),
    ("2027-01-19", "Unlock 3", "353M shares unlock at 6:00 AM (203M A + 151M N)"),
    ("2027-01-29", "Jan 29", "Your example view date (Jan 30 is a Saturday)"),
    ("2027-02-02", "Unlock 4", "353M shares unlock at 6:00 AM"),
    ("2027-02-19", "Feb expiry", "Monthly options expiry"),
    ("2027-02-24", "Report? (scenario)", "First report assumed Feb 24 after the close; date not announced"),
    ("2027-03-19", "Mar expiry", "Quarterly expiry; Nasdaq-100 float update trades this close"),
]
idx = [int(dates.get_loc(pd.Timestamp(d))) for d, _, _ in NODES]

rng = np.random.default_rng(20261214)
pick = np.sort(rng.choice(N, size=min(M, N), replace=False))
# Q sample: draw M paths from the Q-base in proportion to their market weights (systematic resampling), so the sample
# is equally weighted under Q and needs no weight vector on the page
cwq = np.cumsum(wqb_all / wqb_all.sum())
u = (np.arange(M) + rng.uniform()) / M
pickq = np.minimum(np.searchsorted(cwq, u), len(cwq) - 1)
ess_q = float(1.0 / np.sum((wqb_all / wqb_all.sum()) ** 2))


def fund_nav(L, close=close):
    N = close.shape[0]
    lr = np.column_stack([np.full(N, S0), close])
    r = lr[:, 1:] / lr[:, :-1] - 1.0
    g = 1.0 + L * r + (1.0 - L) * R / 252.0 - COST[L] / 252.0
    return np.cumprod(np.maximum(g, 0.0), axis=1)


def q16(x):
    v = np.clip(np.round(np.log(np.maximum(x, 1e-6)) * 2000.0), -32767, 32767).astype("<i2")
    return base64.b64encode(v.tobytes()).decode("ascii")


up_lvl, dn_lvl = 1.20 * S0, 0.85 * S0
first = lambda h: np.where(h.any(axis=1), h.argmax(axis=1), 127).astype(np.int16)


def sample_set(cl, hi, op, pk):
    """Stock, ANUU and ANDD at the nodes for the picked paths; the first session a GTC sell at +20% fills (open gaps
    above, or the high reaches it) and the first close at or below -15%; the exit prices."""
    st = cl[pk][:, idx] / S0
    au = fund_nav(2.0, cl)[pk][:, idx]
    ad = fund_nav(-2.0, cl)[pk][:, idx]
    hu = (hi[pk] >= up_lvl) | (op[pk] >= up_lvl)
    hd = cl[pk] <= dn_lvl
    fu_, fd_ = first(hu), first(hd)
    n = len(pk)
    sp = np.where(fd_ < 127, cl[pk][np.arange(n), np.minimum(fd_, cl.shape[1] - 1)] / S0, 1.0)
    upx = np.where(fu_ < 127, np.maximum(op[pk][np.arange(n), np.minimum(fu_, cl.shape[1] - 1)], up_lvl) / S0, 1.0)
    return {"stock": q16(st), "anuu": q16(au), "andd": q16(ad), "first_up": fu_.tolist(), "first_stop": fd_.tolist(),
            "stop_px": [round(float(x), 4) for x in sp], "up_px": [round(float(x), 4) for x in upx]}, st


setP, stock = sample_set(close, high, opn, pick)
setQ, stockq = sample_set(closeq, highq, opnq, pickq)

ch = pd.read_csv(C.ST / "data" / "chains" / "ANT_rh_20261214_close.csv")
ch = ch[(ch.bid_price > 0) & (ch.ask_price > ch.bid_price)]
chain = {}
for d, _, _ in NODES:
    g = ch[ch.expiration_date == d]
    if g.empty:
        continue
    g = g[(g.strike_price >= 0.6 * S0) & (g.strike_price <= 1.7 * S0)]
    g = g[(g.ask_price - g.bid_price) <= 0.5 * (g.ask_price + g.bid_price)]
    chain[d] = [{"K": float(r.strike_price), "t": r.type[0], "b": round(float(r.bid_price), 2),
                 "a": round(float(r.ask_price), 2), "iv": round(float(r.implied_volatility), 4)
                 if pd.notna(r.implied_volatility) else None, "oi": int(r.open_interest) if pd.notna(r.open_interest) else None}
                for r in g.sort_values(["type", "strike_price"]).itertuples()]

ov = json.loads((OUT / "overlays.json").read_text()) if (OUT / "overlays.json").exists() else {"events": []}
cards = json.loads((G / "player_cards.json").read_text()) if (G / "player_cards.json").exists() else {}
data = {
    "asof": "2026-12-14 close", "S0": S0, "r": R, "borrow": BORROW, "model": "ant-p1.0",
    "n_model_paths": int(N), "n_sample": int(len(pick)), "ess_market_weights_full": round(ess_q, 1),
    "sets": {"P": setP, "Q": setQ},
    "set_notes": {"P": "real-world model paths, equally weighted",
                  "Q": "market-consistent paths: Q-base resampled in proportion to weights that reprice the Dec 14 close chain under martingale and fair-exit constraints; equally weighted after resampling"},
    "cards": cards,
    "fund_cost_annual": {"ANUU": COST[2.0], "ANDD": COST[-2.0]},
    "half_spread": {"stock": 0.0005, "ANUU": 0.0004, "ANDD": 0.0008},
    "nodes": [{"date": d, "label": lab, "note": note, "session": i + 1,
               "expiry": d in chain} for (d, lab, note), i in zip(NODES, idx)],
    "enc": "int16 little-endian, value = round(2000*ln(x)); x = price/S0 or fund NAV ratio; row-major [path][node]",
    "chain": chain,
    "overlays": ov.get("events", []),
    "state": {k: pm.get(k) for k in ("ant_state_ratio", "ant_state_ratio_cc", "yz10", "vol_level_median")},
}
(G / "graph_data.json").write_text(json.dumps(data, separators=(",", ":")))
print("paths", len(pick), "ESS of full market weights", round(ess_q, 1), "size KB", round((G / "graph_data.json").stat().st_size / 1024))
for k, (d, lab, _) in enumerate(NODES):
    x, y = stock[:, k], stockq[:, k]
    print(d, lab, "P median", round(float(np.median(x)), 3), "P(>=1.2)", round(float((x >= 1.2).mean()), 3),
          "Q(>=1.2)", round(float((y >= 1.2).mean()), 3), "P(<=0.85)", round(float((x <= 0.85).mean()), 3),
          "Q(<=0.85)", round(float((y <= 0.85).mean()), 3), "Q median", round(float(np.median(y)), 3))
