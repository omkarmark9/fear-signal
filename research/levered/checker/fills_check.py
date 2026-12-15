"""Independent checker item (3): trace exit fills from raw bars with own logic (no team engine import).
Usage: python -I fills_check.py DATA_DIR PAIRS EARNINGS TRADES_DIR OUT_CSV
Bars: split/dividend-adjusted OHLC = raw OHLC x adj_close/close. Synthetic +2x fund bar from the stock bar relative to
the prior close: F_{t-1} x max(1 + 2 (X_t/S_{t-1} - 1) - 0.118/252, 0). Actual fund: own adjusted bars (relative to
prior fund close), synthetic relative bar on invalid or bad (|R_F - 2 r| > 0.25) sessions.
Fill rules (PREREG 7.4): K1 resting (limit at limit if H reaches it, at open if O above; stop at stop if L reaches it,
at open if O below; same bar -> stop first); K2 close only; K3 open and close; KM target resting, stop at close."""
import sys, os, json
import numpy as np, pandas as pd

data_dir, pairs_path, earn_path, trades_dir, out_path = sys.argv[1:6]
USE_TEAM_X2_LEVELS = len(sys.argv) > 6 and sys.argv[6] == "teamx2"
SPEC = sys.argv[7] if len(sys.argv) > 7 else "r1"
frames = []
for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet"):
    frames.append(pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "open", "high", "low", "close", "adj_close"]))
P = pd.concat(frames); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2021-06-01") & (P.date <= "2025-06-30")]
fac = P.adj_close / P.close
for c in ("open", "high", "low"):
    P[c] = P[c] * fac
P["close"] = P.adj_close
calq = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
cal = calq[calq >= "2022-01-03"]  # engine index 0 = 2022-01-03
off = int((calq < "2022-01-03").sum())
piv = {c: P.pivot(index="date", columns="ticker", values=c).reindex(calq) for c in ("open", "high", "low", "close")}
pairs = pd.read_csv(pairs_path).set_index("ticker")
E = pd.read_parquet(earn_path, columns=["symbol", "report_date"]); E["report_date"] = pd.to_datetime(E["report_date"])


def bars(tk):
    return np.column_stack([piv[c][tk].to_numpy() for c in ("open", "high", "low", "close")])


def atr14(b, i):
    O, H, L, C = b.T
    pc = np.r_[np.nan, C[:-1]]
    tr = np.nanmax(np.column_stack([H - L, np.abs(H - pc), np.abs(L - pc)]), axis=1)
    ok = np.where(np.isfinite(tr) & np.isfinite(C))[0]
    ok = ok[ok <= i]
    trs = tr[ok]
    a = np.nanmean(trs[:14])
    for x in trs[14:]:
        a = a + (x - a) / 14
    return a


def ewma_s(b, i):
    C = b[:, 3]
    r = np.diff(np.log(C[: i + 1]))
    r = r[np.isfinite(r)]
    v = np.mean(r[:20] ** 2) if len(r) >= 20 else np.mean(r ** 2)
    for x in r:
        v = 0.94 * v + 0.06 * x * x
    return np.sqrt(v)


def fund_ok_start(f):
    r = pairs.loc[f]
    s = pd.Timestamp(r.first_trade_date)
    if pd.notna(r.prior_leverage):
        s = max(s, pd.Timestamp(str(r.leverage_change_date).split(" ")[0]))
    return s


def vehicle_rel_bars(u, veh, f, i0, i1):
    """relative bars (O,H,L,C)/F_entry for sessions i0+1..i1 (calendar-q indexes), plus count of synthetic sessions."""
    S = bars(u)
    out = []; F = 1.0; nsyn = 0
    Fb = bars(f) if (veh == "fund_actual" and f in piv["close"].columns) else None
    st = fund_ok_start(f) if veh == "fund_actual" else None
    for t in range(i0 + 1, i1 + 1):
        if veh == "stock":
            out.append(S[t] / S[i0, 3]); continue
        syn = np.maximum(1 + 2 * (S[t] / S[t - 1, 3] - 1) - 0.118 / 252, 0)
        rel = syn
        if Fb is not None:
            ok = np.all(np.isfinite(Fb[t])) and np.isfinite(Fb[t - 1, 3]) and calq[t - 1] >= st
            if ok:
                rf = Fb[t] / Fb[t - 1, 3]
                if abs((rf[3] - 1) - 2 * (S[t, 3] / S[t - 1, 3] - 1)) <= 0.25:
                    rel = rf
                else:
                    nsyn += 1
            else:
                nsyn += 1
        out.append(F * rel); F = F * rel[3]
    return np.array(out), nsyn


def simulate(rb, T, Sl, cad, maxh, forced_close=None, trail=None, x4=None):
    """rb: relative bars after entry (entry = 1). Returns list of parts (k sessions after entry, price, weight, reason)."""
    parts = []; w = 1.0; hi = 1.0; amb = False
    for k in range(1, len(rb) + 1):
        O, H, L, C = rb[k - 1]
        stop = Sl
        if trail is not None:
            stop = hi - trail if Sl is None else max(Sl, hi - trail)
        if x4 is not None and x4.get("scaled") and k > x4["scaled"]:
            stop = max(1.0, hi - x4["trail"])
        tgt = T if (x4 is None or not x4.get("scaled")) else None
        st_res = cad in ("K1",); tg_res = cad in ("K1", "KM")
        st_open = cad in ("K1", "K3"); tg_open = cad in ("K1", "K3", "KM")
        # open
        if stop is not None and st_open and O <= stop:
            parts.append((k, O, w, "stop_open")); return parts, amb
        if tgt is not None and tg_open and O >= tgt:
            if x4 is not None:
                parts.append((k, O, 0.5, "target_open")); w = 0.5; x4["scaled"] = k
            else:
                parts.append((k, O, w, "target_open")); return parts, amb
        # intraday
        if cad == "K1" or (cad == "KM"):
            hitS = (stop is not None and st_res and L <= stop)
            hitT = (tgt is not None and tg_res and H >= tgt and (x4 is None or not x4.get("scaled") or x4["scaled"] != k))
            if hitS and hitT:
                amb = True; parts.append((k, stop, w, "stop")); return parts, amb
            if hitS:
                parts.append((k, stop, w, "stop")); return parts, amb
            if hitT:
                if x4 is not None:
                    parts.append((k, tgt, 0.5, "target")); w = 0.5; x4["scaled"] = k
                else:
                    parts.append((k, tgt, w, "target")); return parts, amb
        # close
        if cad in ("K2", "K3", "KM") and stop is not None and C <= stop:
            parts.append((k, C, w, "stop")); return parts, amb
        if cad in ("K2", "K3") and tgt is not None and C >= tgt:
            if x4 is not None:
                parts.append((k, C, 0.5, "target")); w = 0.5; x4["scaled"] = k
            else:
                parts.append((k, C, w, "target")); return parts, amb
        if forced_close is not None and k == forced_close:
            parts.append((k, C, w, "earnings")); return parts, amb
        if k == maxh or k == len(rb):
            parts.append((k, C, w, "time" if k == maxh else "window_end")); return parts, amb
        hi = max(hi, C)
    return parts, amb


def trace(tr, veh, ex, setting, cad):
    u = tr.ticker; d = pd.Timestamp(tr.signal_date)
    i0 = int(np.searchsorted(calq.values, d.to_datetime64()))
    assert calq[i0] == d
    assert i0 - off == int(tr.entry_i), (i0 - off, tr.entry_i)
    f = tr.get("fund_ticker", None); f = f if isinstance(f, str) else None
    Sb = bars(u)
    maxh = {"X0": 5, "X1": 30, "X2": 10, "X3": 40, "X4": 40, "X5": 10}[ex]
    i1 = min(i0 + maxh, len(calq) - 1)
    rb, nsyn = vehicle_rel_bars(u, veh, f, i0, i1)
    L = 1 if veh == "stock" else 2
    atr = atr14(Sb, i0) / Sb[i0, 3] * L  # fraction of price
    s = ewma_s(Sb, i0) * L
    T = Sl = trail = None; x4 = None; forced = None
    if ex == "X1":
        T, Sl = (1.2, 0.85) if setting == "fixed" else (1.4, 0.5)
        ed = E.loc[E.symbol == u, "report_date"]
        pos = sorted(int(p) for p in np.searchsorted(calq.values, ed.values) if p > i0)
        if pos:
            forced = pos[0] - 1 - i0
            if forced > maxh:
                forced = None
    elif ex == "X2":
        a = 1.5 if setting == "a15b10" else 1.0
        T, Sl = np.exp(a * s * np.sqrt(5)), np.exp(-1.0 * s * np.sqrt(5))
        if USE_TEAM_X2_LEVELS:  # separate the level formula (s definition) from the fill logic
            T, Sl = tr.target0 / tr.entry_px, tr.stop0 / tr.entry_px
    elif ex == "X3":
        trail = 3 * atr
    elif ex == "X4":
        Sl = 1 - 1.5 * atr; T = 1 + 3 * atr; x4 = {"trail": 3 * atr}
    elif ex == "X5":
        pre = Sb[i0 - 1, 3] / Sb[i0, 3]; low = Sb[i0, 2] / Sb[i0, 3]
        if veh != "stock":
            pre = 1 + 2 * (pre - 1)  # fund pre-drop close relative to entry (daily reset over 1 session)
            low = 1 + 2 * (low - 1)
        T = pre if setting == "full" else 1 + (pre - 1) / 2
        Sl = low - atr
        if T <= 1:
            T = None
    parts, amb = simulate(rb, T, Sl, cad, maxh, forced_close=forced, trail=trail, x4=x4)
    k = 0.0005 if veh == "stock" else 0.001
    ret = sum(w * px * (1 - k) for _, px, w, _ in parts) / (1 + k) - 1
    hold = sum(w * kk for kk, _, w, _ in parts) / sum(w for _, _, w, _ in parts)
    return dict(levels_T=T, levels_S=Sl, parts=[(kk, round(px * tr.entry_px, 6), w, r) for kk, px, w, r in parts],
                ret=ret, hold=hold, amb=amb, nsyn=nsyn, atr_frac=atr, s=s)


picks = []
spec = [("R1-stock-X1_fixed-K1", ["target_open", "target_open", "stop_open", "stop_open", "target", "stop", "earnings", "time"]),
        ("R1-stock-X1_fixed-K2", ["target", "stop"]), ("R1-stock-X1_fixed-K3", ["target_open", "stop_open"]),
        ("R1-stock-X1_fixed-KM", ["stop", "target"]),
        ("R1-stock-X3-K1", ["stop", "stop_open", "time"]), ("R1-stock-X3-K2", ["stop"]),
        ("R1-stock-X4-K1", ["MULTI", "MULTI", "stop_open"]), ("R1-stock-X4-KM", ["MULTI"]),
        ("R1-stock-X5_full-K1", ["target_open", "stop"]), ("R1-stock-X5_mid-K1", ["target"]),
        ("R1-stock-X2_a10b10-K1", ["target", "stop_open", "stop"]), ("R1-stock-X2_a15b10-K1", ["target"]),
        ("R1-fund_actual-X1_fixed-K1", ["target", "stop_open", "stop"]), ("R1-fund_actual-X1_lev-K1", ["time", "target"]),
        ("R1-fund_synth-X1_fixed-K1", ["target_open", "stop"]), ("R1-fund_synth-X3-K1", ["stop"]),
        ("R1-fund_actual-X2_a10b10-K1", ["target", "stop"]), ("R1-fund_actual-X4-K1", ["MULTI"])]
if SPEC == "k2":
    spec = [("R1-stock-X1_fixed-K2", ["target_close", "stop_close", "earnings"]), ("R1-stock-X1_fixed-KM", ["stop_close", "target_open"]),
            ("R1-stock-X3-K2", ["stop_close", "time"]), ("R1-stock-X3-K3", ["stop_open", "stop_close"]),
            ("R1-stock-X2_a10b10-K1", ["target", "stop_open", "stop"]), ("R1-stock-X2_a10b10-K2", ["target_close", "stop_close"]),
            ("R1-fund_synth-X1_fixed-K2", ["target_close", "stop_close"]), ("R1-fund_actual-X2_a10b10-K1", ["target", "stop"]),
            ("R1-fund_synth-X4-K1", ["MULTI"]), ("R1-stock-X5_full-KM", ["stop_close"]), ("R1-fund_actual-X3-K2", ["stop_close"])]
elif SPEC == "ml":
    spec = [("M09-stock-X2_a15b10-K1", ["AMB", "AMB"]), ("M09-fund_synth-X2_a10b10-K1", ["AMB", "AMB"]), ("M09-stock-X1_fixed-K1", ["target_open", "stop_open"]),
            ("M09-fund_actual-X3-K1", ["stop"]), ("M09-fund_actual-X1_fixed-K2", ["stop_close"])]
rows = []
for fid, wants in spec:
    p = os.path.join(trades_dir, fid + ".parquet")
    if not os.path.exists(p):
        rows.append(dict(id=fid, status="file missing")); continue
    t = pd.read_parquet(p)
    _, veh, exs, cad = fid.split("-")
    ex, _, setting = exs.partition("_")
    used = set()
    for wnt in wants:
        if wnt == "AMB":
            cand = [j for j in range(len(t)) if bool(t.ambiguous.iat[j])]
        elif wnt == "MULTI":
            cand = [j for j in range(len(t)) if len(json.loads(t.parts.iat[j]) if isinstance(t.parts.iat[j], str) else t.parts.iat[j]) > 1]
        else:
            cand = [j for j in range(len(t)) if t.reason.iat[j] == wnt]
        cand = [j for j in cand if j not in used]
        if not cand:
            rows.append(dict(id=fid, want=wnt, status="no such trade")); continue
        j = cand[len(cand) // 2]; used.add(j)
        tr = t.iloc[j]
        try:
            res = trace(tr, veh, ex, setting, cad)
        except Exception as e:  # noqa
            rows.append(dict(id=fid, want=wnt, ticker=tr.ticker, signal_date=str(tr.signal_date)[:10], status="error " + repr(e)))
            continue
        tparts = json.loads(tr.parts) if isinstance(tr.parts, str) else [list(x) for x in tr.parts]
        team_parts = [(int(a) - int(tr.entry_i), round(float(b), 6), float(c), str(dd).replace("_close", "")) for a, b, c, dd in tparts]
        same_exit = [x[0] for x in res["parts"]] == [x[0] for x in team_parts]
        px_ok = all(abs(a[1] - b[1]) / b[1] < 2e-3 for a, b in zip(res["parts"], team_parts)) and len(res["parts"]) == len(team_parts)
        rsn_ok = [x[3] for x in res["parts"]] == [x[3] for x in team_parts]
        rows.append(dict(id=fid, want=wnt, ticker=tr.ticker, fund=tr.get("fund_ticker", None), signal_date=str(tr.signal_date)[:10],
                         entry_px=tr.entry_px, team_target0=tr.target0, chk_target=None if res["levels_T"] is None else res["levels_T"] * tr.entry_px,
                         team_stop0=tr.stop0, chk_stop=None if res["levels_S"] is None else res["levels_S"] * tr.entry_px,
                         team_parts=team_parts, chk_parts=res["parts"], team_ret=float(tr.ret), chk_ret=res["ret"],
                         team_hold=float(tr.hold), chk_hold=res["hold"], team_slip=float(tr.get("slippage", np.nan)), team_amb=bool(tr.get("ambiguous", False)),
                         chk_amb=res["amb"], team_nsyn=int(tr.get("n_synth_held", -1)), chk_nsyn=res["nsyn"],
                         match=bool(same_exit and px_ok and rsn_ok and abs(res["ret"] - tr.ret) < 2e-3)))
R = pd.DataFrame(rows)
R.to_csv(out_path, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(R[[c for c in ["id", "want", "ticker", "signal_date", "team_parts", "chk_parts", "team_ret", "chk_ret", "match", "status"] if c in R]].to_string())
print("traced", int(R.get("match", pd.Series(dtype=bool)).notna().sum()), "matched", int(R.get("match", pd.Series(dtype=bool)).fillna(False).sum()))
