import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
exec(open("/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis/tier1_index.py").read().split("out = {}")[0])
w = px.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
rows = []
for typ in ("spx_add", "ndx_add"):
    for i in meta.index[meta["event_type"] == typ]:
        m = meta.loc[i]; da = key.get((m["ticker"], m["event_type"], m["event_date"]))
        if da is None or pd.isna(da): continue
        a = int(cal.get_loc(da)) - int(m["i0"])
        i0 = int(m["i0"])
        x = AR.loc[i, a:0]
        car_a0 = x.sum() if x.notna().all() else np.nan
        car_a1 = AR.loc[i, a + 1:0].sum() if a < 0 else 0.0
        raw = w[m["ticker"]].iloc[i0] / w[m["ticker"]].iloc[i0 + a] - 1
        q = w["QQQ"].iloc[i0] / w["QQQ"].iloc[i0 + a] - 1
        rows.append((typ, m["ticker"], str(cal[i0].date()), a, car_a0, AR.loc[i, a], car_a1, raw, q))
D = pd.DataFrame(rows, columns=["typ", "tk", "d0", "a", "car_a0", "ar_a", "car_a1_0", "raw_a_close_to_0", "qqq"])
for typ, g in D.groupby("typ"):
    print(typ, len(g), "a median", g.a.median(), "a dist", g.a.value_counts().sort_index().to_dict())
    print("  mean car[a,0] %.4f  AR[a] %.4f  car[a+1,0] %.4f  raw close(a)->close(0) %.4f  qqq %.4f" % (g.car_a0.mean(), g.ar_a.mean(), g.car_a1_0.mean(), g.raw_a_close_to_0.mean(), g.qqq.mean()))
