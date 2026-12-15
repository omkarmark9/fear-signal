"""Descriptive event-time profile of index additions (feeds the ANT overlay; not a test).
Mean AR by day relative to day 0 (last session before the effective date), episode-clustered SE."""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
exec(open("/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis/tier1_index.py").read().split("out = {}")[0])
import json
res = {}
for typ in ("ndx_add", "spx_add"):
    ids = meta.index[meta["event_type"] == typ]
    ep = C.nonchain_episodes(meta.loc[ids, "i0"].to_numpy(), 5)
    A = AR.loc[ids, -10:10]
    base_var = float(np.nanmean(AR.loc[ids, -30:-11].to_numpy() ** 2))
    rows = {"base_daily_sd": float(np.sqrt(base_var))}
    for d in range(-10, 11):
        x = pd.DataFrame({"v": A[d].to_numpy(), "ep": ep}).dropna().groupby("ep")["v"].mean()
        rows[d] = {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n_ep": int(len(x)),
                   "var_ratio": float(np.nanmean(A[d].to_numpy() ** 2) / base_var)}
    for (a, b) in ((-3, 0), (-1, 0), (0, 0), (1, 1), (1, 3), (1, 5), (1, 10), (-10, -4)):
        v = AR.loc[ids, a:b].sum(axis=1, min_count=b - a + 1)
        x = pd.DataFrame({"v": v.to_numpy(), "ep": ep}).dropna().groupby("ep")["v"].mean()
        rows[f"CAR[{a},{b}]"] = {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n_ep": int(len(x)),
                                 "t": float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))}
    res[typ] = rows
    print(typ, {k: (round(v["mean"] * 100, 2), round(v.get("t", v["mean"] / v["se"]), 2), v["n_ep"], round(v.get("var_ratio", float("nan")), 2)) for k, v in rows.items() if isinstance(v, dict)})
json.dump(res, open(C.ST / "results" / "tier1" / "index_profile.json", "w"), indent=1)
