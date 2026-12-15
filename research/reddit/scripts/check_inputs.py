# Existence checks only: tickers, dates, row counts. No returns are computed.
import sys
import pandas as pd
core_p, ndx_p, ipo_p, ndx_csv, ipo_csv = sys.argv[1:6]
core = pd.read_parquet(core_p, columns=["date", "ticker"])
core["date"] = pd.to_datetime(core["date"])
print("CORE tickers:", sorted(core.ticker.unique()))
print(core.groupby("ticker").date.agg(["min", "max", "count"]).to_string())
spy = pd.DatetimeIndex(sorted(core.loc[core.ticker == "SPY", "date"].unique()))
pos = {d: i for i, d in enumerate(spy)}
last = spy[-1]
ndx = pd.read_csv(ndx_csv)
adds = ndx[ndx.action == "add"].copy()
print("\nNDX adds:", len(adds), "| types:", adds["type"].value_counts().to_dict())
print("listing_type counts:", adds["listing_type"].astype(str).str[:20].value_counts().to_dict())
pn = pd.read_parquet(ndx_p, columns=["date", "ticker"])
pn["date"] = pd.to_datetime(pn["date"])
have = pn.groupby("ticker").date.agg(["min", "max"])
rows = []
for r in adds.itertuples():
    e = pd.Timestamp(r.eff_date)
    i = spy.searchsorted(e)
    ok_e = i < len(spy) and spy[i] == e
    t = r.ticker
    h = have.loc[t] if t in have.index else None
    cover_m1 = h is not None and i - 1 >= 0 and h["min"] <= spy[i - 1]
    i21 = i + 21
    cover_21 = h is not None and i21 < len(spy) and h["max"] >= spy[i21]
    rows.append((t, r.ann_date, r.ann_time_et, r.eff_date, r.eff_timing, r.type, str(r.listing_type)[:12], ok_e, h is not None, cover_m1, cover_21, i21 < len(spy)))
R = pd.DataFrame(rows, columns=["t", "ann", "ann_time", "eff", "eff_timing", "type", "listing", "eff_is_session", "in_panel", "has_eff_m1", "has_eff_p21", "p21_in_sample"])
pd.set_option("display.width", 250)
print(R.to_string())
print("in panel:", R.in_panel.sum(), "| full +21 coverage:", (R.has_eff_m1 & R.has_eff_p21).sum(), "| eff year counts:", pd.to_datetime(R.eff).dt.year.value_counts().sort_index().to_dict())
ipo = pd.read_csv(ipo_csv)
print("\nIPOs:", len(ipo), ipo.tier.value_counts().to_dict())
pi = pd.read_parquet(ipo_p, columns=["date", "ticker", "open"])
pi["date"] = pd.to_datetime(pi["date"])
hv = pi.groupby("ticker").date.agg(["min", "max", "count"])
ipo["ftd"] = pd.to_datetime(ipo.first_trade_date)
ipo["in_panel"] = ipo.ticker.isin(hv.index)
ipo["first_bar_is_ftd"] = [ (t in hv.index) and hv.loc[t, "min"] == d for t, d in zip(ipo.ticker, ipo.ftd)]
ipo["n_bars"] = [hv.loc[t, "count"] if t in hv.index else 0 for t in ipo.ticker]
ipo["ftd_in_core_sessions"] = ipo.ftd.isin(spy)
cols = ["ticker", "tier", "pricing_date", "first_trade_date", "offer_price", "gross_proceeds_base_usd", "exchange", "still_listed", "in_panel", "first_bar_is_ftd", "n_bars", "ftd_in_core_sessions"]
print(ipo.sort_values("ftd")[cols].to_string())
print("primary in panel w/ first bar = ftd:", ipo[(ipo.tier == "primary")].first_bar_is_ftd.sum(), "of", (ipo.tier == "primary").sum())
print("same-ftd clusters (primary):", ipo[ipo.tier == "primary"].ftd.value_counts().loc[lambda s: s > 1].to_dict())
