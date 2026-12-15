"""Write code/config.json, the machine-readable twin of docs/PREREG.md (frozen with it in docs/FROZEN.txt).

Run once, before any strategy return is computed:
  nice -n 19 /home/user/.venv-edge/bin/python -I make_config.py DATA_DIR PAIRS_CSV EARNINGS_PARQUET OUT_JSON
It reads DEV prices (for the universe counts) and SPY session dates through 2026-11-27 (dates only, to count holdout
blocks); it computes no strategy return.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np      # noqa: E402
import pandas as pd     # noqa: E402

import engine as E      # noqa: E402

DATA_DIR, PAIRS, EARN, OUT = sys.argv[1:5]

# ------------------------------------------------------------------------------------------------ facts from data
raw = E.read_price_files(DATA_DIR)
cal_all = E.session_calendar(raw, E.DATA_START, E.HO_END)          # SPY session dates only
panel = E.build_panel(raw, cal=cal_all, end=E.DEV_END)
pairs = E.load_pairs(PAIRS)
names = E.universe_names(pairs, panel)
fmap = E.primary_funds(pairs, panel)
bl_dev = E.blocks(panel.cal, "DEV")
bl_ho = E.blocks(cal_all, "HOLDOUT")
mem = E.block_universe(panel, names, bl_dev)
per_block = mem[mem["member"]].groupby("block")["ticker"].nunique()
FIRST_T, FIRST_M = 15, 26
data_files = {f: E.sha256_file(os.path.join(DATA_DIR, f)) for f in E.PRICE_FILES}
data_files["letf_pairs.csv"] = E.sha256_file(PAIRS)
data_files[os.path.basename(EARN)] = E.sha256_file(EARN)


def bdate(window, b, col="start"):
    t = bl_dev if window == "DEV" else bl_ho
    return str(pd.Timestamp(t.loc[t["block"] == b, col].iloc[0]).date())


full_dev = set(bl_dev.loc[bl_dev["full"], "block"].astype(int))


def pool_blocks(u, first):
    if not panel.has(u):
        return 0
    b = mem[(mem["ticker"] == u) & mem["member"] & (mem["block"] >= first)]["block"].astype(int)
    return int(len(set(b) & full_dev))


named = []
for u, f_brief in [("MU", "MUU"), ("NVDA", "NVDL"), ("TSM", "TSMX"), ("ALAB", "ALA"), ("CRDO", "CRD"),
                   ("CBRS", "CBRX"), ("ANT", "ANUU")]:
    g = E.fund_list(pairs, 2.0)
    g = g[g["underlying"] == u]
    f_used = E.NAMED_PAIRS[u]
    row = g[g["ticker"] == f_used]
    r = row.iloc[0] if len(row) else None
    named.append({
        "underlying": u, "fund_named_in_brief": f_brief, "fund_used": f_used,
        "note": ("" if f_brief == f_used else f"the brief's ticker {f_brief} is not a +2x long fund on {u} in "
                 f"letf_pairs.csv; the +2x long fund there is {f_used}"),
        "all_plus2x_long_funds": sorted(g["ticker"].tolist()),
        "first_trade_date": None if r is None or pd.isna(r["first_trade_date"]) else str(r["first_trade_date"].date()),
        "stated_leverage_start": None if r is None or pd.isna(r["eff_start"]) else str(r["eff_start"].date()),
        "aum_usd_snapshot": None if r is None else float(r["aum_usd"]),
        "stock_has_dev_prices": bool(panel.has(u)),
        "fund_has_dev_prices": bool(panel.has(f_used)),
        "dev_member_blocks": int(mem[(mem["ticker"] == u) & mem["member"]]["block"].nunique()) if panel.has(u) else 0,
        "dev_full_member_blocks_T_pool": pool_blocks(u, FIRST_T),
        "dev_full_member_blocks_M_pool": pool_blocks(u, FIRST_M),
    })

# ------------------------------------------------------------------------------------------------ common pieces
KELLY = {"phi": 0.5, "K2": E.K2_DECISION, "budget_b": 1.0, "e_max": 2.0, "holdings": "frontier",
         "rule": "engine.kelly_frontier(m_hat, v_hat, phi=0.5, K2=0.118, b=1, e_max=2); engine.holdings(e, 'frontier')"}
M_PRIOR = 0.10
WEEKLY = {"decision": "weekly", "definition": "every 5th session counted from the pool's opening close "
          "(the close before the pool's first block); the opening close of every run is always traded"}
MONTHLY = {"decision": "monthly", "definition": "the close before each 21-session block (the refit closes)"}
DAILY = {"decision": "daily", "definition": "every session"}
HAR = {"v_hat": "HAR", "definition": "engine.har_walkforward on RV = engine.rv_daily (Parkinson + overnight gap), "
       "h = 21, pooled over the universe names, refit monthly, purge+embargo 5, min_train 250, back-transform "
       "exp(fit + s^2/2), annualized x252"}
EWMA = {"v_hat": "EWMA", "definition": "engine.ewma_var(daily simple returns, lambda 0.94, seed 20) x 252, through the decision close"}
LOG2ARITH = "m_hat = (252/h) x mu_hat_h + v_hat/2 (forecast h-session log return to arithmetic annual drift)"
WF = {"window": "expanding from 2022-01-03", "min_train_sessions": 250, "refit": "monthly: the close before each "
      "21-session block", "purge_embargo": "a sample at close d with label horizon h is used by a refit at close r "
      "only if d + h <= r - 5 (engine.train_mask)", "features": "data through the decision close only (VIX: the "
      "previous session's close, since VIX settles after the equity close)", "training_names": "every universe "
      "name with complete features (membership filters trading, not training)"}

variants = [
    # ------------------------------------------------------------------ theorem family
    {"id": "T01", "family": "T", "kind": "path", "pool": "T",
     "name": "Growth-optimal (fractional Kelly) exposure, EWMA variance",
     "description": "Weekly at the close: e = kelly_frontier(m_hat = 0.10, v_hat = EWMA(0.94) x 252, phi 0.5); trade "
                    "when |e - e_held| > 0.10; hold e on the stock/fund/cash frontier (stock+cash up to 1, stock+fund "
                    "above 1, never fund+cash).",
     "params": {"m_hat": M_PRIOR, **KELLY, **EWMA, **WEEKLY, "band": 0.10},
     "sources": ["https://doi.org/10.1002/j.1538-7305.1956.tb03809.x", "https://doi.org/10.2307/1926560",
                 "https://doi.org/10.1016/0022-0531(71)90038-X", "https://doi.org/10.1016/S1872-0978(06)01009-X",
                 "https://doi.org/10.1137/090760805"]},
    {"id": "T02", "family": "T", "kind": "path", "pool": "T",
     "name": "Growth-optimal (fractional Kelly) exposure, HAR-RV variance",
     "description": "T01 with v_hat = the pooled walk-forward HAR-RV forecast of the next 21 sessions' variance.",
     "params": {"m_hat": M_PRIOR, **KELLY, **HAR, **WEEKLY, "band": 0.10},
     "sources": ["https://doi.org/10.1093/jjfinec/nbp001", "https://doi.org/10.1086/296071",
                 "https://doi.org/10.1016/S1872-0978(06)01009-X"]},
    {"id": "T03", "family": "T", "kind": "path", "pool": "T",
     "name": "Kelly with a Thorp-shrunk own-drift estimate",
     "description": "T02 with m_hat = lambda x max(0, 252 x mean daily simple return over the last 252 sessions), "
                    "lambda = t^2/(1+t^2), t = that mean / its standard error (sd/sqrt(252)).",
     "params": {"m_hat": "thorp_shrunk_trailing_252", **KELLY, **HAR, **WEEKLY, "band": 0.10},
     "sources": ["https://doi.org/10.1016/S1872-0978(06)01009-X", "docs/survey_math.md T09"]},
    {"id": "T04", "family": "T", "kind": "path", "pool": "T",
     "name": "Volatility-managed exposure (Moreira-Muir)",
     "description": "Monthly: e = min(c / RV21, 2), RV21 = 252 x mean squared daily return over the last 21 sessions, "
                    "c = 1 / (expanding mean of 1/RV21 over the name's history through the decision close), so the "
                    "historical mean exposure is 1; frontier holdings; band 0.10.",
     "params": {"v_hat": "RV21", "scale": "expanding harmonic mean (point in time)", "e_max": 2.0,
                "holdings": "frontier", **MONTHLY, "band": 0.10},
     "sources": ["https://doi.org/10.1111/jofi.12513", "https://doi.org/10.1016/j.jfineco.2020.04.015"]},
    {"id": "T05", "family": "T", "kind": "path", "pool": "T",
     "name": "Gayed-Bilello 200-day rule: +2x fund above, cash below",
     "description": "Daily at the close: e = 2 (the +2x fund) if the adjusted close > its 200-session SMA, else 0.",
     "params": {"sma": 200, "above": 2.0, "below": 0.0, "holdings": "frontier", **DAILY, "band": 0.0},
     "sources": ["https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701",
                 "https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/"]},
    {"id": "T06", "family": "T", "kind": "path", "pool": "T",
     "name": "200-day rule: +2x fund above, stock below",
     "description": "T05 with e = 1 (the stock) below the SMA.",
     "params": {"sma": 200, "above": 2.0, "below": 1.0, "holdings": "frontier", **DAILY, "band": 0.0},
     "sources": ["https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701"]},
    {"id": "T07", "family": "T", "kind": "path", "pool": "T",
     "name": "200-day rule on the stock: stock above, cash below",
     "description": "T05 with e = 1 above and 0 below (no leverage).",
     "params": {"sma": 200, "above": 1.0, "below": 0.0, "holdings": "frontier", **DAILY, "band": 0.0},
     "sources": ["https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701"]},
    {"id": "T08", "family": "T", "kind": "path", "pool": "T",
     "name": "Volatility pumping: 50% +2x fund / 50% cash, rebalanced",
     "description": "Exposure 1 held as half fund, half cash (mode fund_cash); weekly, rebalance when the drifted "
                    "exposure leaves 1 +/- 0.10. Compared with holding the fund and holding the stock.",
     "params": {"e": 1.0, "holdings": "fund_cash", **WEEKLY, "band": 0.10},
     "sources": ["https://doi.org/10.1111/j.1467-9965.1991.tb00002.x", "https://doi.org/10.1137/090760805"]},
    {"id": "T09", "family": "T", "kind": "path", "pool": "T",
     "name": "Shannon's demon: 50% stock / 50% cash, rebalanced",
     "description": "Exposure 0.5 in the stock (mode stock_cash); weekly, band 0.10.",
     "params": {"e": 0.5, "holdings": "stock_cash", **WEEKLY, "band": 0.10},
     "sources": ["https://doi.org/10.1111/j.1467-9965.1991.tb00002.x"]},
    {"id": "T10", "family": "T", "kind": "event", "pool": "R1",
     "name": "Growth-optimal vehicle for the R1 drop-rebound signal",
     "description": "On each R1 event, size e = kelly_frontier(m_hat, v_hat, phi 0.5) with m_hat = lambda x the "
                    "annualized mean log return per session of all earlier completed R1 trades in the stock (X0), "
                    "plus v_hat/2, lambda = t^2/(1+t^2) (t = their episode t), v_hat = EWMA x 252 at the signal close; "
                    "hold the frontier mix (stock + cash up to 1, stock + fund above 1); X0 = 5 sessions, and the "
                    "event exit grid with each leg exiting by its own vehicle's rule (events.T10). No trade until 12 "
                    "earlier independent episodes exist.",
     "params": {"entry": "R1", "phi": 0.5, "K2": E.K2_DECISION, "min_prior_episodes": 12, "H": 5, "v_hat": "EWMA",
                "m_hat_history": "earlier completed R1 stock trades under X0 (exits fixed at entry + 5), whatever "
                                 "exit is being run", "exits": "events.T10"},
     "sources": ["/home/user/fear-signal/research/single/REPORT.md", "https://doi.org/10.1016/S1872-0978(06)01009-X"]},
    # ------------------------------------------------------------------ ML family
    {"id": "M01", "family": "M", "kind": "path", "pool": "M",
     "name": "Gradient-boosted trees on Alpha158 (qlib LightGBM benchmark; sklearn HistGradientBoosting stand-in)",
     "description": "Forecast of the 5-session log return from the 158 Alpha158 features (VWAP = (H+L+C)/3, flagged) "
                    "plus QQQ and SMH 5/21-session returns and VIX level and 5-session change (lagged one session); "
                    "m_hat from the forecast, v_hat = HAR; Kelly frontier, weekly, band 0.10.",
     "params": {"features": "Alpha158 (qlib/contrib/data/loader.py Alpha158DL defaults) + market", "label":
                "log(C_{t+5}/C_t)", "model": "HistGradientBoostingRegressor(learning_rate=0.2, max_depth=8, "
                "max_leaf_nodes=210, l2_regularization=580.9768, max_features=0.8879, max_iter=1000, "
                "early stopping: warm-start in steps of 10 on the training part, best validation MSE on the last "
                "126 sessions of the training window, patience 50, model used as fitted)", "mapping": LOG2ARITH,
                **KELLY, **HAR, **WEEKLY, "band": 0.10, "walk_forward": WF,
                "faithful_measurement": "daily IC and RankIC of the faithful label (CSZScore of C_{t+2}/C_{t+1}-1), "
                "t on 21-session blocks; reported, not selected on",
                "deviations": ["sklearn HistGradientBoosting lacks lambda_l1=205.6999 and subsample=0.8789",
                               "VWAP is not on disk", "pooled US names, not CSI300", "label not neutralized"]},
     "sources": ["https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM",
                 "https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py"]},
    {"id": "M02", "family": "M", "kind": "path", "pool": "M",
     "name": "MLP sequence model on Deep Momentum Network inputs (CPU stand-in for the LSTM)",
     "description": "sklearn MLPRegressor (the CPU stand-in for the LSTM; no torch here) on the DMN inputs plus the "
                    "last 63 volatility-scaled daily returns; forecasts the volatility-scaled 5-session return; "
                    "m_hat from the forecast, v_hat = HAR; Kelly frontier, weekly, band 0.10.",
     "params": {"inputs": "returns over 1, 21, 63, 126, 252 sessions / (sigma_t sqrt(k)), sigma_t = EWM sd span 60; "
                "MACD (8,24), (16,48), (32,96) normalized as in Lim et al.; last 63 daily returns / sigma_t",
                "label": "log(C_{t+5}/C_t) / (sigma_t sqrt(5))", "model": "MLPRegressor(hidden_layer_sizes=(H,), "
                "activation='tanh', solver='adam'), H in {5,10,20} x alpha in {1e-4,1e-3,1e-2} chosen on the last 10% "
                "of the training window (time-ordered); epochs by partial_fit up to 200 with patience 10 on that "
                "block; mean of 5 seeds", "mapping": LOG2ARITH, **KELLY, **HAR, **WEEKLY, "band": 0.10,
                "walk_forward": WF,
                "deviations": ["MLP in place of the LSTM (sklearn proxy)", "forecast-then-Kelly in place of the "
                               "Sharpe-ratio loss", "long-only"]},
     "sources": ["https://arxiv.org/abs/1904.04912", "https://github.com/kieranjwood/trading-momentum-transformer"]},
    {"id": "M03", "family": "M", "kind": "path", "pool": "M",
     "name": "Random forests for return and volatility into the Merton rule (Pinelis-Ruppert)",
     "description": "Two forests: the next-21-session log return and the next-21-session volatility; m_hat and v_hat "
                    "from them; Kelly frontier (phi 0.5; the paper's gamma 4 noted), monthly, band 0.10.",
     "params": {"features": "log returns over 5, 21, 63, 126, 252; Parkinson vol over 5, 21, 63; log distance from "
                "SMA200; drawdown from the 252-session high; QQQ and SMH returns over 21, 63; VIX (lagged) level and "
                "21-session change", "targets": ["log(C_{t+21}/C_t)", "sqrt(mean RV_{t+1..t+21})"],
                "model": "RandomForestRegressor(n_estimators=500, max_features=1/3, min_samples_leaf in {50, 200, "
                "1000} chosen on the last 126 sessions of the training window, random_state=20261215, n_jobs=1)",
                "mapping": "m_hat = 12 x mu_hat_21 + v_hat/2; v_hat = 252 x sigma_hat_21^2", **KELLY, **MONTHLY,
                "band": 0.10, "walk_forward": WF},
     "sources": ["https://arxiv.org/abs/2003.00656"]},
    {"id": "M04", "family": "M", "kind": "path", "pool": "M",
     "name": "Two-state Markov-switching regime model into the Kelly rule",
     "description": "statsmodels MarkovRegression(k_regimes=2, trend='c', switching_variance=True) on daily log "
                    "returns x100 per name, expanding window, refit monthly; filtered probabilities only; one-step "
                    "state forecast gives the mixture mean and variance; Kelly frontier, weekly, band 0.10.",
     "params": {"fit": "fit(search_reps=10), seed 20261215; parameters of the last refit applied to data through "
                "each decision close (filtered, never smoothed)", "mapping": "p = P' p_{t|t}; mu = sum p_k mu_k; "
                "var = sum p_k (s_k^2 + mu_k^2) - mu^2; v_hat = 252 var; m_hat = 252 mu + v_hat/2",
                **KELLY, **WEEKLY, "band": 0.10, "walk_forward": WF},
     "sources": ["https://www.statsmodels.org/stable/generated/statsmodels.tsa.regime_switching.markov_regression.MarkovRegression.html",
                 "https://doi.org/10.2307/1912559", "https://github.com/hmmlearn/hmmlearn"]},
    {"id": "M05", "family": "M", "kind": "path", "pool": "M",
     "name": "Statistical jump model regimes into the Kelly rule",
     "description": "Statistical jump model (K=2) on DD10, SR20, SR60, pooled centroids, online forward DP (no "
                    "backtracking), one-day delay; m_hat = the training mean daily simple return of the inferred state "
                    "x 252, v_hat = HAR; Kelly frontier, daily, band 0.10.",
     "params": {"features": "DD10 = sqrt(EWM_hl10(min(r,0)^2)); SR20 = EWM_hl20(r)/sqrt(EWM_hl20(min(r,0)^2)); SR60 "
                "likewise; standardized with the training mean and sd", "model": "minimize sum 0.5||x_t - "
                "theta_s||^2 + lambda x switches; coordinate descent; n_init 10 (k-means++), max_iter 1000, tol 1e-8; "
                "states ordered by mean return", "lambda_grid": [0, 5, 15, 35, 70, 150], "lambda_choice": "at each "
                "refit, the trailing (up to 504 sessions) pooled Sharpe of the 0/1 rule with a one-day delay and 5 bp",
                "delay_sessions": 1, **KELLY, **HAR, **DAILY, "band": 0.10, "walk_forward": WF},
     "sources": ["https://arxiv.org/abs/2402.05272", "https://github.com/Yizhan-Oliver-Shu/jump-models"]},
    {"id": "M06", "family": "M", "kind": "path", "pool": "M",
     "name": "Statistical jump model, the paper's 0/1 rule (bull = stock, bear = cash)",
     "description": "M05's online state with the published trading rule: e = 1 in the bull state, 0 in the bear "
                    "state, one-day delay, daily.",
     "params": {"bull": 1.0, "bear": 0.0, "delay_sessions": 1, "holdings": "frontier", **DAILY, "band": 0.0},
     "sources": ["https://arxiv.org/abs/2402.05272"]},
    {"id": "M07", "family": "M", "kind": "path", "pool": "M",
     "name": "Gradient-boosted volatility forecaster into the Kelly rule",
     "description": "HistGradientBoostingRegressor forecasts log mean RV over the next 21 sessions; v_hat from it; "
                    "Kelly frontier with m_hat = 0.10, weekly, band 0.10.",
     "params": {"features": "log RV_d, log mean RV over 5, 22, 63; r_t, |r_t|, r_t 1{r_t<0}; 5- and 21-session "
                "returns; VIX (lagged) level and 5-session log change; QQQ log mean RV over 22", "label":
                "log mean RV_{t+1..t+21}", "model": "HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, "
                "max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0), time-ordered early stopping as M01",
                "mapping": "v_hat = 252 exp(fit + s^2/2)", "m_hat": M_PRIOR, **KELLY, **WEEKLY, "band": 0.10,
                "walk_forward": WF},
     "sources": ["http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf",
                 "https://doi.org/10.1093/jjfinec/nbp001"]},
    {"id": "M08", "family": "M", "kind": "path", "pool": "M",
     "name": "Fitted Q-iteration agent choosing cash, stock or the +2x fund",
     "description": "Fitted Q-iteration (Ernst, Geurts and Wehenkel 2005) with extra-trees; weekly actions cash "
                    "(e=0), stock (e=1), fund (e=2); reward = the sleeve's 5-session log growth net of switching "
                    "costs; policy = argmax Q.",
     "params": {"state": "M02's 8 DMN inputs (no sequence), log HAR v_hat, one-hot previous action", "gamma": 0.9,
                "iterations": 10, "regressor": "ExtraTreesRegressor(n_estimators=200, min_samples_leaf=50, "
                "max_features=1.0, random_state=20261215) with the action one-hot as input", "transitions": "every "
                "(name, weekly decision) in the training window with all 3 actions and all 3 previous actions "
                "(rewards are counterfactually computable because the agent does not move prices)",
                **WEEKLY, "band": 0.0, "walk_forward": WF},
     "sources": ["https://www.jmlr.org/papers/v6/ernst05a.html", "https://github.com/AI4Finance-Foundation/FinRL"]},
    {"id": "M09", "family": "M", "kind": "path+event", "pool": "M",
     "name": "Direct classification policy (cash / stock / fund)",
     "description": "HistGradientBoostingClassifier on M01's features predicts which of cash, stock or the +2x fund "
                    "has the best net 5-session log growth; weekly e = 0/1/2 by the arg max. Discrete entries for the "
                    "exit grid: a weekly close where the arg max becomes 'fund' (it was not 'fund' at the name's "
                    "previous decision); edge = p_fund - max(p_stock, p_cash), recomputed every session for X6.",
     "params": {"label": "argmax over {cash: 0, stock: log growth - 2 x 5 bp, fund: log growth - 2 x 10 bp} over "
                "close t -> t+5", "model": "HistGradientBoostingClassifier(learning_rate=0.1, max_depth=6, "
                "max_leaf_nodes=63, l2_regularization=10.0, max_iter=500), time-ordered early stopping as M01",
                **WEEKLY, "band": 0.0, "entry_horizon_H": 5, "walk_forward": WF},
     "sources": ["https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM",
                 "https://github.com/hudson-and-thames/meta-labeling"]},
]
assert len(variants) <= 24

excluded = [
    {"candidate": "variance-risk-premium rule (covered call or cash-secured put vs the 2x fund)", "reason":
     "no option price history on disk: the only chain file is one ANT snapshot (ant/data/chains/"
     "ANT_rh_20261214_close.csv); a backtest would need daily chains; a forward snapshot log is the only honest test"},
    {"candidate": "chronos_bolt and other time-series foundation models (TimesFM, Moirai, Lag-Llama, Kronos)",
     "reason": "need torch: PyPI torch pulls about 1.75 GB of CUDA wheels (over the 2 GB budget) and the CPU-only "
               "wheel is on download.pytorch.org, not PyPI; Kronos also overlaps its pretraining data; published "
               "zero-shot R^2 on US daily returns is negative (docs/survey_ml.md)"},
    {"candidate": "LSTM / attention / graph nets (DMN-LSTM, ALSTM, TRA, HIST, Momentum Transformer)",
     "reason": "need torch or TensorFlow; M02 is the declared sklearn MLP stand-in"},
    {"candidate": "deep RL ensembles (FinRL PPO/A2C/DDPG, Zhang-Zohren-Roberts)", "reason":
     "need torch; M08 is the declared fitted-Q stand-in"},
    {"candidate": "meta-labeling of R1", "reason": "R1 has about 300 DEV-era trades in under 90 episodes; power too low "
     "(docs/survey_ml.md); its secondary-classifier idea is covered by M09's edge-decay exit"},
    {"candidate": "Moreira-Muir with HAR and GJR-GARCH Kelly variants", "reason": "covered by T02/T04; GJR per name "
     "per month exceeds the CPU budget"},
    {"candidate": "long +2x and -2x pairs (variance-ratio bet), fund-flow reversal, deep-ITM calls, FTAP density bets",
     "reason": "survey_math T12/T13/T15/T17: no AUM history and no option history on disk; the pair bet's DEV "
               "identity check already showed a negative unconditional mean"},
]

# ------------------------------------------------------------------------------------------------ exit layer
EXITS_EVENT = [("X0", ""), ("X1", "fixed"), ("X1", "lev"), ("X2", "a15b10"), ("X2", "a10b10"), ("X3", ""),
               ("X4", ""), ("X5", "full"), ("X5", "mid"), ("X6", "")]


def cadences_for(x):
    if x in ("X0", "X6"):
        return ["any"]
    if x in ("X1", "X4", "X5"):
        return ["K1", "K2", "K3", "KM"]
    return ["K1", "K2", "K3"]


combos = []


def add(cid, **kw):
    combos.append({"id": cid, **kw})


path_ids = [v["id"] for v in variants if v["kind"] in ("path", "path+event")]
for vid in path_ids:
    add(f"{vid}", entry=vid, kind="path", exit="none", setting="", cadence="none", vehicle="frontier")
lev_paths = [v for v in path_ids if v not in ("T07", "T09", "M06")]
for vid in lev_paths:
    for st in ("dd15", "dd25"):
        for cad in ("K1", "K2", "K3"):
            add(f"{vid}-X7{st}-{cad}", entry=vid, kind="path", exit="X7", setting=st, cadence=cad, vehicle="frontier")
for src, vehicles, allowed in (("R1", ("stock", "fund_actual", "fund_synth"), {"X0", "X1", "X2", "X3", "X4", "X5"}),
                               ("M09", ("stock", "fund_actual", "fund_synth"), {"X0", "X1", "X2", "X3", "X4", "X6"})):
    for veh in vehicles:
        for x, st in EXITS_EVENT:
            if x not in allowed or (x == "X1" and st == "lev" and veh == "stock"):
                continue
            for cad in cadences_for(x):
                sid = f"{src}-{veh}-{x}{('_' + st) if st else ''}-{cad}"
                add(sid, entry=src, kind="event", exit=x, setting=st, cadence=cad, vehicle=veh)
for x, st in EXITS_EVENT:                      # T10: legs exit independently, X1 'fixed' on both legs, no X6
    if x == "X6" or (x == "X1" and st == "lev"):
        continue
    for cad in cadences_for(x):
        add(f"T10-mix-{x}{('_' + st) if st else ''}-{cad}", entry="T10", kind="event", exit=x, setting=st,
            cadence=cad, vehicle="frontier_mix")
K = len(combos)
assert len({c["id"] for c in combos}) == K
count = pd.Series([c["entry"] for c in combos]).value_counts()

cfg = {
    "plan": "levered-fund round: finance theorems and ML models generate leverage and entry rules; exits and "
            "monitoring cadences are pre-registered; one stock and its +2x fund are chosen on DEV only",
    "status": "frozen with docs/PREREG.md; any later change is a dated amendment at the end of PREREG.md",
    "created": "2026-12-15",
    "engine": {"path": "code/engine.py", "version": E.ENGINE_VERSION, "tests": "code/test_engine.py"},
    "data": {"dir": "scratchpad/ant/data (read-only)", "files_sha256": data_files,
             "vix": "research/edge/scoreedge.vix_closes(cutoff, refresh=False) read-only (no bytecode, cached Cboe "
                    "and FRED files), else ^VIX in core.parquet; never refreshed from the network in this round",
             "survivorship": "the panels hold no bars for the 68 closed funds (Yahoo drops delisted symbols), so "
                             "actual-fund results exclude closed funds; where a name's fund is missing the synthetic "
                             "fund is used and flagged"},
    "windows": {"data_start": "2022-01-03",
                "DEV": {"start": "2022-01-03", "end": "2025-06-30", "sessions": int(len(panel.cal)),
                        "full_blocks": int(bl_dev["full"].sum()), "partial_last_block_sessions":
                        int((bl_dev["e"] - bl_dev["s"] + 1).iloc[-1])},
                "HOLDOUT": {"start": "2025-07-01", "end": "2026-11-27", "sessions": int(((cal_all >= E.HO_START) &
                            (cal_all <= E.HO_END)).sum()), "full_blocks": int(bl_ho["full"].sum()),
                            "read": "once, only for the finalists listed in docs/FINALISTS.json; engine.check_window "
                                    "enforces it and logs every read to results/holdout_reads.log"},
                "never_used": "sessions after 2026-11-27"},
    "calendar": {"sessions": "dates of SPY bars", "block_sessions": E.BLOCK, "block_anchor": "each window's first "
                 "session; the last partial block counts in totals, not in block t-statistics",
                 "pools": {"T": {"first_block": FIRST_T, "first_session": bdate("DEV", FIRST_T),
                                 "full_dev_blocks": int(((bl_dev["block"] >= FIRST_T) & bl_dev["full"]).sum()),
                                 "why": "the pooled HAR needs 250 training sessions with known 21-session labels"},
                           "M": {"first_block": FIRST_M, "first_session": bdate("DEV", FIRST_M),
                                 "full_dev_blocks": int(((bl_dev["block"] >= FIRST_M) & bl_dev["full"]).sum()),
                                 "why": "252-session features + 250 training sessions + 21-session label + 5 embargo"},
                           "events": {"first_signal": "the 21st session (20 sessions of dollar volume first)",
                                      "force_close": "an open trade is sold at the window's last close (flagged)"}},
                 "holdout_pools": "both path pools use all 16 full HOLDOUT blocks from 2025-07-01; models keep "
                                  "refitting monthly with data through each refit close"},
    "universe": {"definition": "every underlying in letf_pairs.csv with a +2x long fund and price data of its own",
                 "membership": "point in time per 21-session block: >= 252 valid closes since 2022-01-03 through the "
                               "session before the block, and median dollar volume (raw close x volume) over the 20 "
                               "sessions before the block >= $50M",
                 "min_history_sessions": E.MIN_HISTORY, "min_median_dollar_volume": E.MIN_MEDIAN_DV,
                 "dv_window": E.DV_WINDOW, "names_with_price_dev": len(names),
                 "names_with_an_actual_primary_fund_on_disk": int(sum(fmap.get(t) is not None for t in names)),
                 "members_per_dev_block": {"min": int(per_block.min()), "max": int(per_block.max()),
                                           "first_block_with_members": int(per_block.index.min())},
                 "runs": "consecutive member blocks form a run; a run opens at the close before its first block and "
                         "is sold at its last close",
                 "primary_fund": "per underlying: the brief's named fund, else the +2x long fund with price data "
                                 "whose stated leverage started first (ties: larger AUM); engine.primary_funds",
                 "fund_history": "actual returns only for sessions whose previous close is on or after the start of "
                                 "the stated leverage (max of first_trade_date and leverage_change_date when "
                                 "prior_leverage is set) and on or before a closed fund's last trade date; bad bars "
                                 "(|R_fund - 2 r_stock| > 0.25) replaced by the synthetic return and flagged",
                 "selection_bias": "names are in the universe because a +2x fund exists on them by 2026-12; issuers "
                                   "launch funds on popular, strong names, so DEV stock drift is biased upward; every "
                                   "test is an excess over hold-stock in the same names; finalists also get a "
                                   "point-in-time-fund sensitivity (only names whose first +2x fund existed at the "
                                   "block start), reported, not selected on"},
    "named_pairs": named,
    "costs": {"per_side": dict(E.COST), "synthetic_annual": {"plus2x": E.SYN_COST[2.0], "minus2x": E.SYN_COST[-2.0]},
              "synthetic_sensitivity_annual": {"plus2x": E.SYN_COST_SENS[2.0], "minus2x": E.SYN_COST_SENS[-2.0],
                                               "note": "DEV cash-0 medians on actual funds (survey_math 1.1); the "
                                                       "brief's values were measured against 4% cash"},
              "cash_rate": 0.0, "actual_funds": "actual adjusted closes (they embed fees and financing) + 10 bp per "
                                                 "side", "money": "per $10,000"},
    "fills": {"path": "trade at the close of the decision session; returns from the next session on",
              "events": "buy at the close of the signal session (entry_price = that close)",
              "synthetic_bars": "engine.synth_bars: bars from the underlying's bar relative to the prior close; "
                                "the -2x fund's high from the underlying's low",
              "actual_fund_bars": "engine.vehicle_bars: the fund's own bars chained by daily relative moves; "
                                  "invalid or bad sessions take the synthetic relative bar (flagged)",
              "sensitivity": "finalists also run with execution at the next close"},
    "decision_constants": {"K2": E.K2_DECISION, "phi": 0.5, "m_prior": M_PRIOR, "band": 0.10, "budget_b": 1.0,
                           "e_max": 2.0, "m_prior_source": "long-run US stock return of about 10% a year, cash at 0: "
                           "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histret.html"},
    "walk_forward": WF,
    "benchmarks": {"hold_stock": "e = 1 bought at each run's opening close (the primary benchmark)",
                   "hold_fund": "e = 2 in the primary +2x fund (actual where valid, synthetic elsewhere, flagged)",
                   "cash": "e = 0", "events": "R1 in the stock with X0 (5 sessions) is the event benchmark",
                   "dev_validation_output": "results/benchmarks_dev.json (engine benchmarks CLI)"},
    "variants": variants,
    "excluded_candidates": excluded,
    "events": {
        "R1": {"definition": "a close-to-close fall of 10% or more on session 0 in a name of the universe list (the "
                             "underlyings with a +2x fund and prices; the 252-session block-membership filter does not "
                             "apply to events) whose mean dollar "
                             "volume over sessions -20..-1 is at least $1B, with QQQ's session-0 return above -2%, and "
                             "no earnings report on session 0 or -1 (engine.is_earnings_session); buy at the close of "
                             "session 0", "H": 5, "universe": "the round's universe (names with a +2x fund), so all "
                             "three vehicles exist; the prior round's R1 used a wider stock list",
               "vehicles": {"stock": "the stock", "fund_actual": "the primary +2x fund when engine.fund_actual_ok at "
                            "the signal close", "fund_synth": "the synthetic +2x fund on every event"},
               "contamination": "R1 was chosen by the prior round on data through 2026, so its HOLDOUT is not "
                                "clean: R1-based finalists (R1 triples and T10) are labelled at most 'promising'",
               "source": "/home/user/fear-signal/research/single/REPORT.md"},
        "M09": {"definition": "see variant M09: a weekly decision close of a block member where the arg max becomes "
                              "'fund' and the name's previous weekly decision was not 'fund' (no previous decision "
                              "counts as not 'fund')", "H": 5, "vehicles": ["stock", "fund_actual", "fund_synth"],
                "fund_actual": "only when the actual fund is valid at the signal close (engine.fund_actual_ok)"},
        "T10": {"definition": "R1's events from the first one with 12 earlier independent R1 episodes; size and "
                              "vehicle by variant T10", "legs": "stock weight w_S = min(e, 1) for e <= 1, else 2 - e; "
                              "fund weight w_F = max(e - 1, 0); the rest cash at 0", "exits": "each leg exits by its "
                              "own vehicle's rule and cadence (stock leg: levels on the stock; fund leg: levels on "
                              "the fund, X1 'fixed'), so a T10 trade = w_S x R1's stock trade + w_F x R1's fund trade "
                              "(actual fund when fund_actual_ok at the signal close, else synthetic, flagged)",
                "trade_return": "w_S R_S + w_F R_F (per unit of sleeve)", "holding_time": "capital-weighted mean of the "
                "legs' holding times", "controls": "C1, C2, C3 leg by leg with the same weights",
                "metric": "T10 trades are already sized by the rule, so wherever the plan uses G_half, T10 uses its own "
                          "log growth per session held, sum log(1 + R_T10) / sum h (no re-sizing; 'G_own'): in its "
                          "selection, its C1/C2/C3 comparisons, its DSR and PBO block series (f = 1) and its labels",
                "exits_not_run": "X1 'lev' (covered by R1's fund vehicles) and X6 (not a model signal)"}},
    "exit_layer": {
        "defaults": E.EXIT_DEFAULTS,
        "grid": {
            "X0": "time exit at the signal horizon H (R1, M09: 5 sessions)",
            "X1": "target +20% (GTC limit), stop -15%, exit at the close of the session before the next earnings "
                  "report on or after the entry session (no trade if that is the entry session), max hold 30; "
                  "funds: 'fixed' +20%/-15% and 'lev' +20% x L / -25% x L (L = 2: +40% / -50%)",
            "X2": "target E exp(a s sqrt(H)), stop E exp(-b s sqrt(H)), s = EWMA(0.94) daily vol at entry, (a, b) = "
                  "(1.5, 1.0) 'a15b10' and (1.0, 1.0) 'a10b10', max hold 2H",
            "X3": "chandelier: exit when the price falls below the highest close since entry (entry close "
                  "included, through the previous session) minus 3 x ATR(14) at entry, max hold 40",
            "X4": "stop E - 1.5 ATR; sell half at E + 2R (R = 1.5 ATR, GTC limit); then the other half's stop is "
                  "max(E, highest close since entry - 3 ATR), active from the next session; max hold 40; holding "
                  "time of the trade = the capital-weighted mean of the two halves",
            "X5": "drop signals only (R1): target at the vehicle's pre-drop close ('full') or the midpoint of the "
                  "drop ('mid'); stop below the drop-day low minus 1 ATR(14); max hold 10",
            "X6": "model signals only (M09): exit at the close when edge <= 0, max hold 2H",
            "X7": "always-in-market leverage strategies: go to cash when the sleeve value falls 15% ('dd15') or 25% "
                  "('dd25') below its running peak (post-trade closes; the peak restarts at re-entry); re-enter at the "
                  "strategy's next scheduled decision (daily-decision strategies: the weekly calendar)"},
        "atr_and_vol": "Wilder ATR(14) and EWMA(0.94) of the stock through the entry close, as a fraction of the "
                       "price; for a 2x fund vehicle both are multiplied by |L| = 2 (same for actual and synthetic)",
        "cadences": {
            "K1": "resting orders for every level: a limit sells at the limit when the high reaches it, or at the open "
                  "when the open is already above it; a stop sells at the stop when the low reaches it, or at the open "
                  "when the open gaps below it (gap-through, slippage recorded). Primary for selection.",
            "K2": "close only (the owner decides at 3:25 pm ET; the close is the proxy): an exit executes at the "
                  "close when the close is beyond the level; the open, high and low are never read",
            "K3": "open and close: the same checks at the open and at the close",
            "KM": "X1, X4 and X5 as written: the target rests as a GTC limit, the stops are checked at the close "
                  "only (X1 and X5 say 'GTC limit' and 'stop on a close'; X4 sells half 'with a GTC limit' and trails "
                  "the rest with X3, which exits 'when the close falls below' its level)",
            "any": "X0 and X6 exit only at closes, so the cadence does not matter (one combination)",
            "why_uniform": "the brief makes cadence the variable that measures how closely positions are watched, so "
                           "K1/K2/K3 apply the same watching to every level, including levels the grid words as "
                           "'on a close'; KM keeps the literal wording of X1, X4 and X5, and K2 is X3's literal reading "
                           "(written reason, 2026-12-15)"},
        "same_bar": "K1 only: if the high reaches the target and the low reaches the stop on one bar, the stop fills "
                    "first; the best case (target first; for X4 the other half at that close) is recorded and the "
                    "count reported",
        "levels_known_before_bar": "levels come from the entry close or from closes through the previous session; a "
                                   "level computed after a fill acts from the next session",
        "costs": "entry x (1 + k), exit x (1 - k); k = 5 bp stock, 10 bp funds",
        "controls": {
            "C1": "the same trades exited by time at exactly the sessions the rule held each one (X4: each half at "
                  "its own session)",
            "C2": "random-exit placebo: 200 draws (seed 20261215) that permute the rule's holding-time vectors across "
                  "the trades and exit by time; report the rule's percentile on growth at half Kelly",
            "C3": "random-entry placebo: 20 random entry sessions per trade (with replacement, seed 20261215) from the "
                  "same name's eligible sessions in the same calendar quarter, the same exit rule and cadence; "
                  "eligible: the vehicle exists at that close; the source's universe filters hold (R1 and T10: mean "
                  "dollar volume over the prior 20 sessions >= $1B and not an earnings session; M09: block member); at "
                  "least one later session in the window; T10 random entries are sized by T10's rule at that session; "
                  "X5 uses the matched trade's target and stop distances as fractions of the entry price",
            "derived": {"signal_adds": "G_half(signal, rule) - G_half(C3, rule)",
                        "exit_adds": "G_half(C3, rule) - G_half(C3, X0)",
                        "beyond_holding_time": "G_half(rule) - G_half(C1)"},
            "path_X7_placebo": "for X7 on paths: 200 draws that move each run's out-of-market spells (same lengths) "
                               "to random non-overlapping start sessions within the run (seed 20261215); X7 must beat "
                               "its base variant by more than the 90th percentile of the draws",
            "not_in_K": "controls and sensitivities are not counted in K"},
        "first_passage": {
            "applies_to": "fixed-barrier exits: X1, X2, X5 and X4's first phase (target E + 2R, stop E - R)",
            "formula": "engine.fp_two_barrier / fp_prediction: log barriers, horizon = the trade's max hold (X1: "
                       "capped by the earnings exit), volatility = the vehicle's EWMA daily vol at entry",
            "drifts": {"P0_martingale": "nu = -s^2/2 per session (stock price a martingale; for a fund also minus "
                                        "the carry 0.118/252)",
                       "P1_fitted": "nu = the source's DEV mean log return per session of its X0 trades in that "
                                    "vehicle (the same DEV value is used on HOLDOUT)"},
            "monitoring": "K1 continuous; K2 and K3 shift both barriers outward by 0.5826 s (Broadie, Glasserman and "
                          "Kou 1997); KM shifts the stop only",
            "report": "mean predicted p_up, p_dn and E[min(tau, T)] beside the empirical target-hit, stop-hit rates "
                      "and mean hold; differences with an episode t; a rule beating P0 exploits path structure; also "
                      "the optional-stopping regression of survey T11 (mean log return per trade on mean holding time "
                      "across the exits of R1 in the stock)",
            "sources": ["https://en.wikipedia.org/wiki/Reflection_principle_(Wiener_process)",
                        "https://doi.org/10.1111/1467-9965.00035", "https://doi.org/10.1016/j.physa.2010.01.045",
                        "https://doi.org/10.1142/S021902491550020X", "https://doi.org/10.1016/j.finmar.2013.07.001",
                        "https://en.wikipedia.org/wiki/Optional_stopping_theorem"]},
        "fund_drag_decomposition": "for fund vehicles, per trade: fund log return = 2 x stock log return - sum of "
                                   "the held sessions' squared stock log returns - carry x sessions/252 + residual; "
                                   "report the mean variance drag per session held for the rule, C1 and X0",
        "metrics": ["trades", "independent episodes (non-chaining 5-session)", "mean", "median", "% lost", "worst",
                    "mean log return", "log growth per session held", "growth at half Kelly with the 1 - 1/t^2 "
                    "shrink (engine.growth_half_kelly)", "target-hit and stop-hit rates vs P0 and P1",
                    "gap-through count and mean slippage", "close-through count and mean slippage",
                    "same-bar ambiguity count and best case", "mean holding time", "excess over C1 and C2 with "
                    "episode t", "C3: signal adds, exit adds", "calm (VIX close < 20 on the signal session) and "
                    "volatile split", "exit reasons", "fund trades: actual-fund sessions replaced by synthetic bars "
                    "(n_synth_held)", "for exits holding longer than 5 sessions: t of 21-session block sums by entry "
                    "block (overlap check)"]},
    "combinations": combos,
    "combination_counts": {"path_base": len(path_ids), "path_X7": len(lev_paths) * 6,
                           "R1": int(sum(c["entry"] == "R1" for c in combos)),
                           "M09_events": int(sum(c["entry"] == "M09" and c["kind"] == "event" for c in combos)),
                           "T10": int(sum(c["entry"] == "T10" for c in combos)), "total_K": K},
    "metrics": {
        "path": ["annual log growth (cross-name mean of per-name block log growth x 12)", "excess log growth vs "
                 "hold-stock (primary) and vs hold-fund", "block t on full 21-session blocks; Newey-West t (21 lags, "
                 "daily cross-name excess) as a check", "information ratio of block excess growth", "Sharpe of block "
                 "returns with the Lo (2002) standard error", "max drawdown (median and worst run, pooled)",
                 "turnover and cost drag per name-year", "calm (VIX < 20 at the close before the block) vs volatile "
                 "blocks", "share of fund sessions that are synthetic"],
        "sources": {"lo2002": "https://doi.org/10.2469/faj.v58.n4.2453", "newey_west": "https://doi.org/10.2307/1913610",
                    "dsr": "https://doi.org/10.3905/jpm.2014.40.5.094", "pbo": "https://ssrn.com/abstract=2326253",
                    "holm": "https://www.jstor.org/stable/4615733", "bh": "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x",
                    "hlz": "https://doi.org/10.1093/rfs/hhv059"}},
    "multiple_testing": {
        "K": K, "K_definition": "every (entry, exit, setting, cadence) combination tried, including K2/K3/KM "
                                "sensitivities and X7 versions; controls and sensitivities of finalists not counted",
        "dsr": "per finalist on DEV: the Sharpe ratio of its 21-session block series (paths: block excess vs "
               "hold-stock; events: block sums of log(1 + f R) over trades exiting in the block, f = the "
               "combination's DEV half-Kelly fraction with the shrink) against SR0 = engine.expected_max_sr(V, K), "
               "V = the variance of that Sharpe ratio across the combinations of its pool, K = the total K",
        "pbo": "CSCV (engine.pbo_cscv) per pool on DEV: T paths (T01-T09 bases and their X7 versions; columns = daily "
               "cross-name excess vs hold-stock; S = 16), M paths (M01-M09 likewise; S = 16), R1 family events "
               "(R1 and T10 combinations under K1 or 'any'; columns = the 21-session block series above; S = 8) and "
               "M09 events (likewise; S = 8); a pool with PBO > 0.5 caps its finalists at 'promising'",
        "holm": "one family read once on HOLDOUT: each finalist's main hypothesis plus, for a finalist whose exit is "
                "not X0 (event) or that is an X7 version (path), its exit hypothesis; one-sided; Bonferroni, "
                "Benjamini-Hochberg and Harvey-Liu-Zhu t >= 3 reported beside it",
        "dev_holm_all_K": "on DEV every combination gets a one-sided p (paths: block t of the excess vs hold-stock, "
                          "df = blocks - 1; events: episode t of the per-trade excess over its C3 entries, df = "
                          "episodes - 1), Holm-adjusted across all K combinations; the number that clear "
                          "P(T_df >= 2) and each finalist's adjusted p are reported (a screen, not a label)",
        "holdout_stress_all_K": "each finalist's HOLDOUT p is also reported adjusted as if the family had all K members "
                                "(untried combinations at p = 1, i.e. K x p)"},
    "selection": {
        "path": {"pools": ["T", "M"], "per_pool": 2, "rank_by": "DEV information ratio of block excess log growth vs "
                 "hold-stock", "eligible": ["mean DEV block excess vs hold-stock > 0", "> 0 in calm and in volatile "
                 "blocks (a regime with fewer than 3 blocks is waived and noted)", ">= 12 full blocks",
                 "M only: kill rules pass", "X7 versions only: beat the base variant's DEV excess and the 90th "
                 "percentile of the path X7 placebo"], "cadence": "X7 versions selectable only under K1"},
        "event": {"sources": ["R1 (R1 triples and T10)", "M09"], "per_source": 1, "rank_by": "DEV growth per session "
                  "held at half Kelly with the 1 - 1/t^2 shrink", "eligible": [">= 12 DEV episodes", "G_half > 0",
                  "cadence K1 (or 'any' for X0, X6)", "X != X0: G_half above C1's and at or above the 90th "
                  "percentile of C2", "signal adds > 0 (vs C3)", "mean per-trade excess over its C3 entries > 0 "
                  "in calm and in volatile entries (a regime with fewer than 3 episodes is waived and noted)"],
                  "inverse": "no inverse-fund arm is selectable"},
        "carried": "X0 of each event finalist's source and vehicle, each path finalist's base variant, the benchmarks "
                   "(hold stock, hold fund, cash) and the daily-reset identity on actual funds (survey T02, T24) are "
                   "read in the same single HOLDOUT read for comparison, outside the Holm family",
        "max_finalists": 6,
        "kill_rules": ["M01, M02, M03: pooled DEV out-of-sample R^2 of the return forecast vs zero <= 0 -> stop "
                       "(block-bootstrap 90% interval reported)", "M07: pooled DEV QLIKE not below EWMA(0.94)'s -> "
                       "stop", "every M variant: DEV log growth on the M pool must beat hold-stock and T05",
                       "inverse-fund arms are never selected", "M04 and M05: the implied m_hat is scored (R^2) and "
                       "reported but is not a kill criterion (their purpose is risk-state timing)"],
        "if_none": "if no finalist qualifies, HOLDOUT is not read and the round reports that nothing qualified",
        "output": "docs/FINALISTS.json written before the HOLDOUT read: combination ids, DEV statistics, DSR, pool PBO, "
                  "the hypotheses to test, and the SHA-256 of docs/PREREG.md, code/config.json and code/engine.py"},
    "holdout_test": {
        "path": "main H0: mean HOLDOUT block excess log growth vs hold-stock <= 0; Student t on the 16 full blocks "
                "(df 15), one-sided. X7 versions also carry the exit H0: mean HOLDOUT block (X7 version - its base "
                "variant) <= 0",
        "event": "main H0 (the signal adds): mean per-episode (trade log return - mean log return of its 20 C3 entries "
                 "under the same rule and cadence) <= 0; exit H0 for X != X0 (the exit adds beyond the matched "
                 "holding time): mean per-episode (trade log return - its C1 log return) <= 0; Student t over "
                 "non-chaining 5-session episodes (df = episodes - 1), one-sided; raw t vs 0, G_half, excess over C2 "
                 "and X0 reported beside them",
        "labels": {"tested": ">= 12 independent episodes (full blocks or event episodes) and Holm-adjusted one-sided "
                             "p <= P(T_df >= 2) (engine.label), event finalists also HOLDOUT G_half > 0, not "
                             "R1-contaminated, pool PBO <= 0.5; labelled per hypothesis (entry and exit)",
                   "promising": "positive estimate that misses a bar", "failed": "otherwise"},
        "sensitivities_reported": ["next-close execution", "synthetic cost 12.2% / -8.1%", "K2, K3, KM cadences",
                                   "point-in-time fund universe", "actual-fund-only trades"],
        "rule": "a backtest never becomes a live rule by itself"},
    "one_stock_rule": {
        "candidates": "the named pairs whose +2x fund has AUM >= $50M in letf_pairs.csv and >= 12 full DEV blocks "
                      "of membership in the best path finalist's pool",
        "candidates_now": {
            "if_the_best_path_finalist_is_in_the_T_pool": [n["underlying"] + "/" + n["fund_used"] for n in named
                if (n["aum_usd_snapshot"] or 0) >= 5e7 and n["dev_full_member_blocks_T_pool"] >= 12],
            "if_the_best_path_finalist_is_in_the_M_pool": [n["underlying"] + "/" + n["fund_used"] for n in named
                if (n["aum_usd_snapshot"] or 0) >= 5e7 and n["dev_full_member_blocks_M_pool"] >= 12]},
        "pick": "among the candidates, the highest per-name DEV information ratio of excess log growth vs hold-stock "
                "under the path finalist with the highest DEV IR; it must be positive; ties: larger AUM; no path "
                "finalist -> no pick",
        "confirm": "per-name HOLDOUT excess vs hold-stock > 0, reported with its t (single name, 16 blocks: a "
                   "confirmation, not a test)",
        "selection_bias": "best of up to 3 names under the best of the finalists: winner's curse inflates the "
                          "per-name DEV IR; AUM is a 2026-12-14 snapshot (capacity filter, mild look-ahead); ALAB, "
                          "CRDO, CBRS, ANT are excluded by AUM or missing DEV history"},
    "formats": {
        "root": "results/variants/<variant_id>/",
        "targets.parquet": {"columns": E.TARGET_COLUMNS, "notes": "one row per (date, ticker) where the strategy "
                            "has a view; target = desired exposure e in [0, 2] as of that close (NaN = no view); "
                            "decision = scheduled decision session; mode in frontier/fund_cash/stock_cash; optional "
                            "m_hat, v_hat"},
        "entries.parquet": {"columns": E.ENTRY_COLUMNS, "notes": "one row per discrete entry and vehicle; "
                            "signal_date = entry close; entry_price = the vehicle's close then; horizon = H; edge and "
                            "edge_kind for model signals; size = T10's exposure"},
        "edges.parquet": {"columns": E.EDGE_COLUMNS, "notes": "daily model edge for X6"},
        "forecasts.parquet": {"columns": E.FORECAST_COLUMNS, "notes": "walk-forward forecasts for the R^2/QLIKE "
                              "kill rules"},
        "meta.json": "written by engine.write_variant: config and engine hashes, row counts, holdout flag",
        "exits": "results/exits/<combination id>/trades.parquet + metrics.json",
        "validation": "engine.write_variant refuses frames that fail engine.validate_*"},
    "privacy": "no account sizes, positions or personal data; money per $10,000",
    "orders": "never place, route or approve an order",
}

with open(OUT, "w") as fh:
    json.dump(cfg, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("variants", len(variants), "K", K, dict(count))
print("candidates", cfg["one_stock_rule"]["candidates_now"])
print("pools", json.dumps(cfg["calendar"]["pools"]))
print("windows", json.dumps(cfg["windows"]))
