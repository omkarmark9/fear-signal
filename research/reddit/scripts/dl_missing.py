# One batched yfinance download of names missing from the panels; saves long format. Existence check only.
import sys, time
import pandas as pd
import yfinance as yf
out = sys.argv[1]
tick = ["WBD", "SPLK", "KVUE", "CRBG", "KLAR", "INIO"]
for attempt in range(3):
    try:
        df = yf.download(tick, start="2022-01-01", end="2026-12-15", auto_adjust=False, group_by="ticker", progress=False, threads=False)
        break
    except Exception as e:
        print("retry", attempt, e); time.sleep(20)
rows = []
for t in tick:
    if t not in df.columns.get_level_values(0):
        print(t, "absent"); continue
    s = df[t].dropna(how="all")
    if s.empty:
        print(t, "empty"); continue
    s = s.rename(columns=str.lower).rename(columns={"adj close": "adj_close"}).reset_index().rename(columns={"Date": "date"})
    s["ticker"] = t
    rows.append(s[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]])
    print(t, s.date.min().date(), s.date.max().date(), len(s))
if rows:
    pd.concat(rows).to_parquet(out, index=False)
