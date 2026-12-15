"""Every illustrative number quoted in docs/survey_math.md that is not printed by sim_switching.py,
measure_inputs.py, empirical_checks.py or liquidity_check.py. Pure arithmetic from the formulas in
sim_switching.py's docstring plus two inputs read from disk: the session calendar (dates only, no prices) and the
DEV inputs in results/measured_inputs_dev.json.

Run: python -I derived_numbers.py PANEL_PARQUET MEASURED_INPUTS_JSON OUT_JSON [SIM_JSON]
(SIM_JSON = results/sim_switching.json; needed only for the section-5 detectable effects, item 12.)
"""
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

DEV0, DEV1 = "2022-01-03", "2025-06-30"
HO0, HO1 = "2025-07-01", "2026-11-27"


def bs(S, K, T, r, s, kind):
    d1 = (math.log(S / K) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
    d2 = d1 - s * math.sqrt(T)
    if kind == "call":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2), norm.cdf(d1)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1), norm.cdf(d1) - 1.0


def main(panel, inputs_json, out_json, sim_json=None):
    out = {}
    # 1. session calendar (dates only)
    d = pd.read_parquet(panel, columns=["date", "ticker"])
    d = d[d["ticker"] == "NVDA"]
    dates = pd.to_datetime(d["date"]).dt.normalize().drop_duplicates().sort_values()
    n_dev = int(((dates >= DEV0) & (dates <= DEV1)).sum())
    n_ho = int(((dates >= HO0) & (dates <= HO1)).sum())
    out["sessions"] = {"dev": n_dev, "dev_years": n_dev / 252, "dev_blocks21": n_dev // 21,
                       "holdout": n_ho, "holdout_years": n_ho / 252, "holdout_blocks21": n_ho // 21}

    # 2. cost frames. kappa_L(frame r0) = c_L - (1 - L)(r_f - r0); prior round measured c_L with r_f = 0.04.
    mi = json.load(open(inputs_json))
    k2_dev, km2_dev = mi["kappa L=+2"]["median"], mi["kappa L=-2"]["median"]
    c2_prior, cm2_prior, rf_prior = 0.118, 0.149, 0.04
    out["cost_frames"] = {
        "dev_cash0": {"k2": k2_dev, "k-2": km2_dev},
        "prior_round_in_cash0": {"k2": c2_prior + rf_prior, "k-2": cm2_prior - 3 * rf_prior},
        "dev_in_tbill_frame_rf4": {"k2": k2_dev - 0.04, "k-2": km2_dev + 3 * 0.04},
        "brief_synthetic_minus_dev_cash0": {"k2": c2_prior - k2_dev, "k-2": cm2_prior - km2_dev},
        "brief_synthetic_minus_prior_in_cash0": {"k2": c2_prior - (c2_prior + rf_prior), "k-2": cm2_prior - (cm2_prior - 3 * rf_prior)},
        "stock2_inverse1_carry_dev_cash0": -km2_dev / 3,
    }

    # 3. log-growth conditions at sigma 0.55 (gamma = stock log growth in the frame)
    v = 0.55 ** 2
    cond = {}
    for name, k2, km2 in (("dev_cash0", k2_dev, km2_dev), ("tbill_rf4", k2_dev - 0.04, km2_dev + 0.12)):
        cond[name] = {"plus2_beats_stock_gamma_gt": v + k2, "multiple_per_year": math.exp(v + k2),
                      "plus2_beats_cash_gamma_gt": v / 2 + k2 / 2,
                      "minus2_beats_cash_gamma_lt": -1.5 * v - km2 / 2, "multiple_per_year_minus": math.exp(-1.5 * v - km2 / 2)}
    out["gamma_conditions_sigma055"] = cond
    out["frontier_cost_gap_e1p5"] = {"k2_dev": 0.25 * k2_dev, "k2_tbill_rf4": 0.25 * (k2_dev - 0.04)}
    # fund + cash at exposure e pays (e/2) k2; stock (+ cash, + fund above b) pays max(e - b, 0) k2: gap (b - e/2) k2 for b <= e <= 2b
    out["fund_cash_extra_carry"] = {f"e{e}": {"k2_dev": (min(e, 2.0) / 2 - max(e - 1.0, 0.0)) * k2_dev,
                                               "k2_tbill_rf4": (min(e, 2.0) / 2 - max(e - 1.0, 0.0)) * (k2_dev - 0.04)}
                                    for e in (0.5, 1.0, 1.5, 2.0)}
    out["shannon_v_over_8_sigma055"] = v / 8
    # small -2x positions: e* = max(phi (m + K-2/2) / v, -2) when m < -K-2/2 (frontier rule, b = 1)
    small = {}
    for name, km2 in (("dev_cash0", km2_dev), ("tbill_rf4", km2_dev + 0.12)):
        for m_ in (-0.05, -0.10, -0.20):
            for phi in (1.0, 0.5):
                e = max(phi * (m_ + km2 / 2) / v, -2.0) if m_ < -km2 / 2 else 0.0
                small[f"{name}_m{m_}_phi{phi}"] = {"e": e, "weight_in_minus2x_fund": -e / 2}
    out["minus2x_small_position_sigma055"] = small
    out["minus2x_entry_threshold_m"] = {"dev_cash0": -km2_dev / 2, "tbill_rf4": -(km2_dev + 0.12) / 2}

    # 4. DEV median name: Kelly and drift t-stat
    f = mi["forecastability_21d_blocks"]
    s, g = f["median_name_ann_vol"], f["median_name_ann_logret"]
    vv = s * s
    m = g + vv / 2
    T = n_dev / 252
    t = m / (s / math.sqrt(T))
    out["dev_median_name"] = {"sigma": s, "gamma": g, "v": vv, "m": m, "kelly_full": m / vv, "kelly_half": 0.5 * m / vv,
                              "years": T, "t_drift": t, "shrink_t2_over_1pt2": t * t / (1 + t * t),
                              "prior_round_shrink_1_minus_1_over_t2": max(0.0, 1 - 1 / (t * t)),
                              "kelly_full_shrunk": t * t / (1 + t * t) * m / vv,
                              "plus2_beats_stock_m_gt": 1.5 * vv + k2_dev}

    # 5. R1 overlay sizing (prior round: +2.8% per 5-session trade, episode t 2.69)
    r1 = {}
    mh, tr = 0.028, 2.69
    m_ann = mh * 252 / 5
    lam = tr * tr / (1 + tr * tr)
    for sig in (0.55, 0.80, 1.00):
        vs = sig * sig
        for phi in (1.0, 0.5):
            ms = lam * m_ann
            e_stock = phi * ms / vs
            if e_stock <= 1:
                e = e_stock
            elif ms <= vs / phi + k2_dev:
                e = 1.0
            else:
                e = min(phi * (ms - k2_dev) / vs, 2.0)
            r1[f"sigma{sig:.2f}_phi{phi:.1f}"] = {"m_ann": m_ann, "lambda": lam, "m_shrunk": ms, "e_opt": e,
                                                  "uses_fund": bool(e > 1.0)}
    out["r1_overlay"] = r1

    # 6. no-trade band half-widths (Gerhold-Guasoni-Muhle-Karbe-Schachermayer 2014, eq. 2.9, leading term)
    band = {}
    for pi, eps, gam in ((0.5, 0.001, 1.0), (1.5, 0.002, 1.0), (1.0, 0.001, 1.0), (0.33, 0.001, 2.0), (1.5, 0.002, 2.0)):
        band[f"pi{pi}_eps{eps}_gamma{gam}"] = (3.0 / (4 * gam) * pi ** 2 * (1 - pi) ** 2) ** (1 / 3) * eps ** (1 / 3)
    out["no_trade_band_halfwidth"] = band

    # 7. Lo (2002) iid s.e. of an annualized Sharpe ratio from monthly blocks (SR near 0)
    bh, bd = n_ho // 21, n_dev // 21
    out["lo2002_se_annual_sr"] = {f"holdout_blocks{bh}": math.sqrt(12 / bh), f"dev_blocks{bd}": math.sqrt(12 / bd),
                                  f"both_blocks{bh + bd}": math.sqrt(12 / (bh + bd)),
                                  "blocks17_as_in_mc": math.sqrt(12 / 17), "blocks42_as_in_mc": math.sqrt(12 / 42)}
    out["mde_calendar_vs_mc_factor"] = {"holdout": math.sqrt(17 / bh), "dev": math.sqrt(42 / bd)}

    # 8. pooled-panel MDE factor sqrt((1 + (N-1) rho) / N) and time factor
    pool = {}
    for N in (10, 20, 40):
        for rho in (0.3, 0.5, 0.7):
            pool[f"N{N}_rho{rho}"] = math.sqrt((1 + (N - 1) * rho) / N)
    out["pooled_mde_factor"] = pool
    out["blocks_factor_dev_plus_holdout_vs_holdout"] = math.sqrt(bh / (bh + bd))

    # 9. deep in-the-money call as a leverage vehicle (BSM, no dividends), sigma 0.55, r 4%, 1 year
    calls = {}
    for K in (0.5, 0.7):
        c, dl = bs(1.0, K, 1.0, 0.04, 0.55, "call")
        p, _ = bs(1.0, K, 1.0, 0.04, 0.55, "put")
        intrinsic_fwd = 1.0 - K * math.exp(-0.04)
        calls[f"K{K}"] = {"call": c, "delta": dl, "exposure_per_capital": dl / c, "put_same_strike": p,
                          "time_value_over_forward_intrinsic": c - intrinsic_fwd,
                          "parity_check_c_minus_p_minus_s_plus_pvk": c - p - 1.0 + K * math.exp(-0.04),
                          "time_value_per_unit_exposure": (c - intrinsic_fwd) / dl}
    out["deep_itm_call_sigma055"] = calls

    # 10. variance-forecast shrink at the measured residual s.d. (upper bound)
    s_res = 0.865239027062995
    out["var_shrink_at_resid_sd"] = {"s": s_res, "lambda": math.exp(-1.5 * s_res ** 2), "share_shrunk": math.exp(-s_res ** 2),
                                     "share_unshrunk": 2 * math.exp(s_res ** 2 / 2) - math.exp(2 * s_res ** 2)}
    # 11. the section-5 rules in the model world as functions of the REALIZED drift m: sigma 0.55, cash 0, DEV +2x
    #     carry, constant variance, no trading costs. K3 = half Kelly with the prior m_hat 0.10 (stock + cash only,
    #     because m_hat < K2 keeps it out of the fund at any variance); K1 = vol-managed with mean exposure 1,
    #     identical to the stock when the variance is constant (its timing effect is in item 12 / section 3.4).
    v55 = 0.55 ** 2
    m_hat, phi_k3 = 0.10, 0.5
    e_k3 = min(phi_k3 * m_hat / v55, 1.0)

    def g_e(e, m_):  # stock + cash region, e <= 1
        return e * m_ - e * e * v55 / 2

    def g_2x(m_):
        return 2 * m_ - 2 * v55 - k2_dev

    def g_stock(m_):
        return m_ - v55 / 2

    ex = {"v": v55, "k2": k2_dev, "e_k3": e_k3, "k3_can_use_fund": bool(m_hat > k2_dev),
          "k3_exposure_by_sigma": {f"sigma{s_}": min(phi_k3 * m_hat / s_ ** 2, 1.0) for s_ in (0.35, 0.45, 0.55, 0.70, 0.80)},
          "half_kelly_fund_entry_m_sigma055": v55 / 0.5 + k2_dev, "full_kelly_fund_entry_m_sigma055": v55 + k2_dev}
    for m_ in (0.10, 0.30, 0.60):
        ex[f"m{m_}"] = {"b&h_2x": g_2x(m_), "b&h_stock": g_stock(m_), "k3": g_e(e_k3, m_),
                        "k3_minus_2x": g_e(e_k3, m_) - g_2x(m_), "k3_minus_stock": g_e(e_k3, m_) - g_stock(m_),
                        "k1_minus_2x": g_stock(m_) - g_2x(m_)}
    ex["breakeven_m"] = {"k3_vs_2x": (2 * v55 + k2_dev - e_k3 ** 2 * v55 / 2) / (2 - e_k3),
                         "k3_vs_stock": v55 * (1 + e_k3) / 2, "k1_vs_2x": 1.5 * v55 + k2_dev}
    out["section5_model_contrasts_sigma055"] = ex

    # 12. per-hypothesis effects and minimum detectable effects (|t| = 2) from the Monte Carlo (17 simulated blocks
    #     per name), scaled to the calendar's holdout blocks and to a pooled panel of 20 names (rho 0.3 to 0.7).
    #     Rows with mean exposure near 1 stand for K1; the m 0.10, phi 0.5 row (exposure 0.2-0.3) stands for K3.
    if sim_json:
        runs = json.load(open(sim_json))["D_vol_timing"]["runs"]

        def run(scen, m_, phi_):
            return next(r for r in runs if r["scenario"] == scen and abs(r["m"] - m_) < 1e-9 and abs(r["phi"] - phi_) < 1e-9)

        wk = ("kelly_ewma_weekly_band_costs", "kelly_rv21_weekly_band_costs")
        near1_const = [("constant_m", 0.3, 1.0), ("constant_m", 0.6, 0.5)]
        near1_prop = [("m_prop_variance", 0.3, 1.0)]
        low = [("constant_m", 0.1, 0.5)]

        def vals(cases, vs, key):
            return [run(*c)[r][vs][key] for c in cases for r in wk]

        cal = math.sqrt(17 / bh)
        f_lo, f_hi = math.sqrt((1 + 19 * 0.3) / 20), math.sqrt((1 + 19 * 0.7) / 20)
        mde = {"H1_k1_vs_stock": vals(near1_const + near1_prop, "vs_stock_bh", "mde_annual_17_blocks"),
               "H2_k3_vs_2x": vals(low, "vs_fund2x_bh", "mde_annual_17_blocks"),
               "H3_k1_vs_2x": vals(near1_const + near1_prop, "vs_fund2x_bh", "mde_annual_17_blocks"),
               "H4_k3_vs_stock": vals(low, "vs_stock_bh", "mde_annual_17_blocks")}
        out["section5_mde"] = {k: {"one_name_17_blocks": [min(x), max(x)],
                                   "one_name_holdout_blocks": [min(x) * cal, max(x) * cal],
                                   "pooled20_holdout_blocks": [min(x) * cal * f_lo, max(x) * cal * f_hi]}
                               for k, x in mde.items()}
        out["section5_mc_effects"] = {
            "H1_weekly_minus_stock_const_drift": vals(near1_const, "vs_stock_bh", "mean_diff_annual"),
            "H1_weekly_minus_stock_m_prop_v": vals(near1_prop, "vs_stock_bh", "mean_diff_annual"),
            "H3_weekly_minus_2x_const_drift": vals(near1_const, "vs_fund2x_bh", "mean_diff_annual"),
            "H3_weekly_minus_2x_m_prop_v": vals(near1_prop, "vs_fund2x_bh", "mean_diff_annual")}
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
