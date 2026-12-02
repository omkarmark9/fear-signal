"""A plain-language action sheet from the latest live outputs (review of 2026-12-01).

trading-live's ticket table (src/fearsignal/trading/live.py, pinned by the prospective lock)
has two traps:
- its "excess" column is unlabelled: ND's is reported from the bearish side (positive means
  the do-not-add call was right), the opposite sign of SR's and of the row's own return;
- it prints the RF exposure as if live while RF is off.
This sheet restates the same numbers with explicit signs and states. It computes nothing new.

Usage: python research/live/action_sheet.py [AS_OF]   (default: the latest live_<date>.json)
"""

from __future__ import annotations

import json
import sys

from fearsignal import pipeline

LIVE = pipeline.OUT / "trading" / "live"
FC = pipeline.OUT / "live"


def sheet(as_of: str | None = None) -> str:
    files = sorted(p for p in LIVE.glob("live_*.json") if "_r" not in p.stem)
    path = LIVE / f"live_{as_of}.json" if as_of else files[-1]
    d = json.loads(path.read_text())
    out = [f"ACTION SHEET: data through the close of {d['as_of_close']}, for the session of {d['next_session']}", ""]
    m1 = d["model1"][-1] if isinstance(d["model1"], list) else None
    if m1:
        out.append(f"Model 1 (market fear): M_pct {float(m1['M_pct']):.2f}, {m1['band']}, "
                   f"{float(m1['breadth']):.0%} of names not calm.")
    fc = FC / f"forecast_{d['next_session']}.json"
    if fc.exists():
        f = json.loads(fc.read_text())
        q = f["market"]["next_m_pct"]
        bands = sorted(f["market"]["next_band_probabilities"].items(), key=lambda kv: -kv[1])
        out.append(f"  Next session: M_pct median {q['q50']:.2f} (90% range {q['q05']:.2f}-{q['q95']:.2f}); "
                   + ", ".join(f"{k} {v:.0%}" for k, v in bands[:3]) + ".")
    out += ["", "Model 2 actions:"]
    status = d["status"]
    by = {}
    for t in d["tickets"]:
        by[(t["ticker"], t["family"])] = t
    for a in d["next_session_actions"]:
        t = by.get((a["ticker"], a["family"]), {})
        if a["family"] == "ND":
            line = f"  DO NOT ADD {a['ticker']} until the window ends ({a['window'].split('-> ')[-1].strip()})"
            if t and t.get("excess") is not None and t.get("ret") is not None:
                rel = -float(t["excess"])           # ND's excess is bearish-side: flip to stock-minus-benchmark
                line += (f"; since the signal ({t['signal']}): stock {float(t['ret']):+.1%}, stock minus beta x basket "
                         f"{rel:+.1%} ({'call working' if rel < 0 else 'call not working so far'})")
            elif t:                                 # a new signal: its window has not started, nothing to mark yet
                line += f"; new signal at the close of {t['signal']}, its window starts at the {t['entry_open']} open"
            out.append(line + ". Tier 1 pilot.")
        elif a["family"] == "SR":
            out.append(f"  {a['ticker']}: SR display only (Tier 0, not traded); window {a['window']}.")
        else:
            out.append(f"  {a['ticker']}: {a['action']}")
    rf = status.get("RF", {})
    out += ["", f"RF risk-off overlay: {rf.get('state', '?')} ({rf.get('why', '')}); the exposure figures in "
                 "trading-live's output are display only while RF is off.",
            "", "No buy, sell or option trade is recommended."]
    return "\n".join(out)


if __name__ == "__main__":
    print(sheet(sys.argv[1] if len(sys.argv) > 1 else None))
