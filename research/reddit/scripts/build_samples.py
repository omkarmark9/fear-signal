# Builds the pre-registered event lists from dates and bar existence only. No prices beyond existence are read.
import sys
import numpy as np
import pandas as pd
A = sys.argv
core_p, ndxp, spxp, ipop, yfp, ndx_csv, ipo_csv, common_dir, outdir = A[1:10]
sys.path.insert(0, common_dir)
from common import nonchain_episodes
def bars(p):
    d = pd.read_parquet(p, columns=["date", "ticker"]); d["date"] = pd.to_datetime(d["date"]).dt.normalize(); return d
core = bars(core_p)
cal = pd.DatetimeIndex(sorted(core.loc[core.ticker == "SPY", "date"].unique()))
src = [("ndx_letf", bars(ndxp)), ("spx", bars(spxp)), ("ipo", bars(ipop)), ("core", core), ("yf", bars(yfp))]
have = {}
for name, d in src:
    for t, g in d.groupby("ticker"):
        have.setdefault(t, (name, set(g.date)))
qqq = set(core.loc[core.ticker == "QQQ", "date"]); vix = set(core.loc[core.ticker == "^VIX", "date"])
ndx = pd.read_csv(ndx_csv); a = ndx[(ndx.action == "add")].copy()
rows = []
for r in a.itertuples():
    e = pd.Timestamp(r.eff_date); i = cal.searchsorted(e)
    if i + 20 >= len(cal):
        continue
    need = [cal[i - 1], cal[i + 20]]
    s = have.get(r.ticker)
    ok = s is not None and all(d in s[1] for d in need) and all(d in qqq for d in need) and cal[i - 2] in vix
    rows.append(dict(ticker=r.ticker, type=r.type, listing=str(r.listing_type).split(" ")[0], ann_date=r.ann_date, eff_date=r.eff_date,
                     entry_day_m1=cal[i - 1].date(), exit_day_p20=cal[i + 20].date(), source=s[0] if s else "none", data_ok=ok, i0=i))
T1 = pd.DataFrame(rows)
prim = T1[(T1.type != "spin_off_add") & T1.data_ok].copy()
prim["episode"] = nonchain_episodes(prim.i0.to_numpy(), 5)
prim["episode21"] = nonchain_episodes(prim.i0.to_numpy(), 21)
T1.to_csv(f"{outdir}/t1_all_adds.csv", index=False); prim.to_csv(f"{outdir}/t1_primary_sample.csv", index=False)
print("T1 adds with day+20 in data:", len(T1), "| non-spin:", (T1.type != "spin_off_add").sum(), "| primary with data:", len(prim),
      "| episodes(5):", prim.episode.nunique(), "| episodes(21):", prim.episode21.nunique())
print("T1 dropped for data:", T1[(T1.type != "spin_off_add") & ~T1.data_ok].ticker.tolist(), "| spin-off adds:", T1[T1.type == "spin_off_add"].ticker.tolist())
print("T1 primary by source:", prim.source.value_counts().to_dict())
print("T1 primary list:", "; ".join(f"{t} {d}" for t, d in zip(prim.ticker, prim.eff_date)))
ipo = pd.read_csv(ipo_csv); ipo["ftd"] = pd.to_datetime(ipo.first_trade_date)
rows = []
for r in ipo.itertuples():
    if r.tier == "subject":
        continue
    i = cal.searchsorted(r.ftd)
    s = have.get(r.ticker)
    has1 = s is not None and r.ftd in s[1]
    has21 = has1 and i + 20 < len(cal) and cal[i + 20] in s[1]
    has61 = has1 and i + 60 < len(cal) and cal[i + 60] in s[1]
    rows.append(dict(ticker=r.ticker, tier=r.tier, first_trade_date=r.ftd.date(), proceeds_base=r.gross_proceeds_base_usd, offer=r.offer_price,
                     source=s[0] if s else "none", has_session1=has1, has_s21=has21, has_s61=has61,
                     vix_prev=cal[i - 1] in vix, i0=i))
T2 = pd.DataFrame(rows)
for tier in (["primary"], ["primary", "secondary"]):
    d = T2[T2.tier.isin(tier) & T2.has_session1].copy()
    ep = nonchain_episodes(d.i0.to_numpy(), 5)
    d21 = T2[T2.tier.isin(tier) & T2.has_s21]; ep21 = nonchain_episodes(d21.i0.to_numpy(), 5)
    d61 = T2[T2.tier.isin(tier) & T2.has_s61]
    print("IPO tiers", tier, "| day-one names:", len(d), "episodes:", len(set(ep)), "| s21 names:", len(d21), "episodes:", len(set(ep21)), "| s61 names:", len(d61))
T2.to_csv(f"{outdir}/t23_ipo_sample.csv", index=False)
print("IPO excluded (no first-trade bar):", T2[~T2.has_session1].ticker.tolist())
print("primary list:", "; ".join(f"{t} {d}" for t, d in zip(T2[T2.tier == 'primary'].ticker, T2[T2.tier == 'primary'].first_trade_date)))
