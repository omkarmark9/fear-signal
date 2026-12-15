"""Counts used in docs/survey_ml.md (sample sizes for the ML test plan).
Usage: python -I survey_counts.py <core.parquet> <panel_ndx_letf.parquet> <letf_pairs.csv> <out.json>
Read-only on inputs. No network."""
import sys, json
import pandas as pd

core_p, panel_p, pairs_p, out_p = sys.argv[1:5]
DEV = ("2022-01-03", "2025-06-30")
HOLD = ("2025-07-01", "2026-11-27")

core = pd.read_parquet(core_p, columns=["date", "ticker", "close"])
core["date"] = pd.to_datetime(core["date"])
spy = core[core["ticker"] == "SPY"].sort_values("date")
d = spy["date"]
n_dev = int(((d >= DEV[0]) & (d <= DEV[1])).sum())
n_hold = int(((d >= HOLD[0]) & (d <= HOLD[1])).sum())
out = {
    "spy_first": str(d.min().date()), "spy_last": str(d.max().date()), "spy_rows": int(len(d)),
    "dev_sessions": n_dev, "holdout_sessions": n_hold,
    "dev_blocks21": n_dev // 21, "holdout_blocks21": n_hold // 21,
    "dev_blocks5": n_dev // 5, "holdout_blocks5": n_hold // 5,
}

pairs = pd.read_csv(pairs_p)
pairs["first_trade_date"] = pd.to_datetime(pairs["first_trade_date"], errors="coerce")
panel = pd.read_parquet(panel_p, columns=["date", "ticker", "close"])
panel["date"] = pd.to_datetime(panel["date"])
cnt = panel.groupby("ticker")["date"].agg(["min", "max", "count"])
in_dev = panel[(panel["date"] >= DEV[0]) & (panel["date"] <= DEV[1])].groupby("ticker")["date"].count()

two = pairs[pairs["leverage"].astype(float).abs().round(2) == 2.0]
out["pairs_rows"] = int(len(pairs))
out["pairs_2x_rows"] = int(len(two))
out["pairs_2x_long"] = int((two["direction"] == "long").sum())
out["pairs_2x_inverse"] = int((two["direction"] == "inverse").sum())
# funds with >= 250 DEV sessions of actual closes in the panel
dev_ok = two[two["ticker"].map(in_dev).fillna(0) >= 250]
out["funds_2x_long_250_dev"] = int((dev_ok["direction"] == "long").sum())
out["funds_2x_inverse_250_dev"] = int((dev_ok["direction"] == "inverse").sum())
in_hold = panel[(panel["date"] >= HOLD[0]) & (panel["date"] <= HOLD[1])].groupby("ticker")["date"].count()
hold_ok = two[two["ticker"].map(in_hold).fillna(0) >= 250]
out["funds_2x_with_250_holdout_sessions"] = int(len(hold_ok))
out["underlyings_with_2x_fund_250_holdout_sessions"] = int(hold_ok["underlying"].nunique())
out["funds_2x_with_250_dev_sessions"] = int(len(dev_ok))
out["underlyings_with_2x_fund_250_dev_sessions"] = int(dev_ok["underlying"].nunique())
und = pairs["underlying"].dropna().unique()
und_dev = pd.Series(und).map(in_dev).fillna(0)
out["underlyings_in_pairs"] = int(len(und))
out["underlyings_with_full_dev"] = int((und_dev >= n_dev - 5).sum())
out["panel_tickers"] = int(panel["ticker"].nunique())
json.dump(out, open(out_p, "w"), indent=1)
print(json.dumps(out, indent=1))
