"""Value of a calibrated return forecast for the vehicle choice at the 25% cap (theory, no market data).
If the true conditional h-session drift mu_t ~ N(m_h, s^2) with s = sqrt(R2) * sigma_h (R2 = share of
return variance the forecast explains), then switching stock(25%) -> +2x fund(25%) when mu_t > H_fund
adds w * E[(mu_t - H_fund)+] per period, and switching stock(25%) -> cash when mu_t < H_cash adds
w * E[(H_cash - mu_t)+]. Baseline = always hold the stock at 25% (no trades). Each switch episode is
treated as isolated (one h-session period), so it pays a full round trip: stock->fund->stock costs
5+10+10+5 = 30 bp, stock->cash->stock costs 5+5 = 10 bp (an upper bound on costs for runs of periods).
H_fund = (c + 1.5 w sigma^2) h/252 + 30 bp, H_cash = 0.5 w sigma^2 h/252 - 10 bp.
Usage: python -I forecast_value.py <out.csv>"""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm

out_p = sys.argv[1]
W, C, H = 0.25, 0.118, 5
RT_FUND, RT_CASH = 0.0030, 0.0010
rows = []
for sigma in (0.5, 0.75, 1.0):
    sig_h = sigma * np.sqrt(H / 252)
    h_fund = (C + 1.5 * W * sigma**2) * H / 252 + RT_FUND
    h_cash = 0.5 * W * sigma**2 * H / 252 - RT_CASH
    for m_ann in (0.0, 0.20):
        m = m_ann * H / 252
        for r2 in (0.001, 0.005, 0.01, 0.02):
            s = np.sqrt(r2) * sig_h
            z = (h_fund - m) / s
            e_fund = s * norm.pdf(z) - (h_fund - m) * norm.sf(z)
            z2 = (h_cash - m) / s
            e_cash = s * norm.pdf(z2) + (h_cash - m) * norm.cdf(z2)
            rows.append(dict(sigma_annual=sigma, mean_drift_annual=m_ann, r2=r2,
                             forecast_sd_per5=s, hurdle_fund_vs_stock_per5=h_fund,
                             share_periods_fund=norm.sf(z),
                             gain_fund_switch_annual_log=W * e_fund * 252 / H,
                             hurdle_stock_vs_cash_per5=h_cash,
                             share_periods_cash=norm.cdf(z2),
                             gain_cash_switch_annual_log=W * e_cash * 252 / H))
df = pd.DataFrame(rows)
df.to_csv(out_p, index=False)
pd.set_option("display.width", 250)
print(df.round(5).to_string(index=False))
