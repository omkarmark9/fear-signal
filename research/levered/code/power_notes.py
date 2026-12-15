"""Small derived numbers quoted in docs/survey_ml.md (no market data, no network).
Usage: python -I power_notes.py <vehicle_breakeven.csv> <survey_counts.json> <out.json>"""
import sys, json, math
import pandas as pd
from scipy import stats

be_p, counts_p, out_p = sys.argv[1:4]
be = pd.read_csv(be_p)
counts = json.load(open(counts_p))
out = {}

# break-even annual drifts expressed per 5 and per 21 sessions (simple scaling mu*h/252)
cols = ["mu_stock25_beats_cash", "mu_fund25_beats_cash", "mu_fund25_beats_stock25", "mu_inverse25_beats_cash_below"]
rows = []
for _, r in be.iterrows():
    d = {"sigma_annual": float(r["sigma_annual"])}
    for c in cols:
        d[c + "_per5"] = float(r[c]) * 5 / 252
        d[c + "_per21"] = float(r[c]) * 21 / 252
    rows.append(d)
out["breakeven_per_horizon"] = rows
# all-in hurdles on the h-session drift including one round trip (stock 5 bp/side, fund 10 bp/side):
# stock vs cash: +10 bp; fund vs cash: +10 bp (fund doubles mu, pays 20 bp); fund vs stock: +10 bp
rt = 0.0010
out["hurdles_per5_with_round_trip"] = [{"sigma_annual": r["sigma_annual"],
    "stock_vs_cash": r["mu_stock25_beats_cash_per5"] + rt,
    "fund_vs_cash": r["mu_fund25_beats_cash_per5"] + rt,
    "fund_vs_stock": r["mu_fund25_beats_stock25_per5"] + rt,
    "inverse_vs_cash_below": r["mu_inverse25_beats_cash_below_per5"] - rt} for r in rows]

# t thresholds: Holm step 1 (most significant test) needs p <= 0.05/m, two-sided, df = blocks - 1
for name in ["holdout_blocks21", "dev_blocks21", "holdout_blocks5"]:
    n = counts[name]
    df = n - 1
    out["t_crit_" + name] = {str(m): float(stats.t.ppf(1 - 0.05 / m / 2, df)) for m in (1, 3, 5, 7, 10, 25)}
    # minimum mean/sd per block for the first Holm step: t = sqrt(n) * mean/sd
    out["min_mean_over_sd_" + name] = {str(m): out["t_crit_" + name][str(m)] / math.sqrt(n) for m in (1, 7, 25)}

# bias of using |r|^2 as a variance forecast for Gaussian returns: E|r| = sigma*sqrt(2/pi)
out["gaussian_abs_return_sq_over_var"] = 2 / math.pi
# Lund thesis leverage thresholds sigma^2 < 2 mu / (k1 + k0)
out["lund_threshold_2_vs_1p5"] = 2 / (2 + 1.5)
out["lund_threshold_1p5_vs_1"] = 2 / (1.5 + 1)

json.dump(out, open(out_p, "w"), indent=1)
print(json.dumps(out, indent=1))
