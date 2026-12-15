"""Break-even drifts for choosing cash, stock or a daily-reset 2x fund under a per-name weight cap.

Used only to illustrate, in docs/survey_ml.md, what an ML model must forecast (drift mu and variance
sigma^2 over the hold) before its signal can pick a vehicle. Pure arithmetic; no market data.

Model (continuous-time, daily rebalanced portfolio, small-weight approximation):
  a portfolio holding weight w of a vehicle with exposure multiple L (1 = stock, 2 = +2x fund,
  -2 = -2x fund) and annual all-in cost c has expected log growth
      g(w, L) = w * (L * mu - c) - 0.5 * (w * L)**2 * sigma**2
  (the fund's internal L(L-1)/2 sigma^2 drag is the difference between daily-reset compounding and a
  buy-and-hold L-times position; with the portfolio rebalanced to weight w every day, the growth of the
  combined position is the expression above).
  Costs: measured median all-in cost of +2x funds 11.8%/yr and of -2x funds 14.9%/yr (prior round,
  research/single/REPORT.md section 6); stock 0 holding cost.
Outputs (printed and written as CSV):
  1. Kelly exposure e* = mu / sigma^2 for a grid of (mu, sigma).
  2. Drift above which a 25%-weight +2x fund beats a 25%-weight stock position.
  3. Drift above which a 25%-weight +2x fund beats cash (g > 0).
  4. Drift below which a 25%-weight -2x fund beats cash.
Usage: python -I vehicle_breakeven.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

C_LONG = 0.118
C_INV = 0.149
W = 0.25


def growth(w: float, lev: float, mu: float, sigma: float, cost: float) -> float:
    return w * (lev * mu - cost) - 0.5 * (w * lev) ** 2 * sigma ** 2


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sigma in (0.30, 0.50, 0.75, 1.00):
        s2 = sigma ** 2
        # fund (w, L=2) vs stock (w, L=1): w*(2mu - c) - 2 w^2 s2 > w*mu - 0.5 w^2 s2
        #   <=> mu > c + 1.5 w s2
        be_fund_vs_stock = C_LONG + 1.5 * W * s2
        # fund vs cash: w*(2mu - c) - 2 w^2 s2 > 0  <=>  mu > c/2 + w s2
        be_fund_vs_cash = C_LONG / 2 + W * s2
        # stock vs cash: mu > 0.5 w s2
        be_stock_vs_cash = 0.5 * W * s2
        # inverse fund vs cash: w*(-2mu - c_inv) - 2 w^2 s2 > 0  <=>  mu < -(c_inv/2 + w s2)
        be_inv_vs_cash = -(C_INV / 2 + W * s2)
        # sanity checks of the closed forms against the growth function
        for mu, a, b in ((be_fund_vs_stock, (W, 2, C_LONG), (W, 1, 0.0)),
                         (be_fund_vs_cash, (W, 2, C_LONG), None),
                         (be_inv_vs_cash, (W, -2, C_INV), None)):
            ga = growth(a[0], a[1], mu, sigma, a[2])
            gb = growth(b[0], b[1], mu, sigma, b[2]) if b else 0.0
            assert abs(ga - gb) < 1e-12, (sigma, mu, ga, gb)
        rows.append({
            "sigma_annual": sigma,
            "kelly_exposure_at_mu_0.20": 0.20 / s2,
            "kelly_exposure_at_mu_0.50": 0.50 / s2,
            "mu_stock25_beats_cash": be_stock_vs_cash,
            "mu_fund25_beats_cash": be_fund_vs_cash,
            "mu_fund25_beats_stock25": be_fund_vs_stock,
            "mu_inverse25_beats_cash_below": be_inv_vs_cash,
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    df.to_csv(out / "vehicle_breakeven.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
