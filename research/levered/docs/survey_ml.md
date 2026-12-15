# ML models for timing single-stock 2x funds: a survey

Written 2026-12-15 for the levered round. This is a survey. None of the "claimed" numbers below was produced on our data. They are quotes from the linked sources. The only numbers computed here are the arithmetic in section 3 and the sample counts in section 7. The code is in `code/` and the outputs are in `results/` (paths below). No account sizes, positions or personal data appear anywhere. Money is per $10,000 of book.

Computed by our code (CPU only, no market-data calls):

| script | output | what it computes |
|---|---|---|
| `code/vehicle_breakeven.py` | `results/vehicle_breakeven.csv` | Kelly exposure and cash/stock/fund/inverse hurdles at a 25% weight (asserts check the closed forms) |
| `code/power_notes.py` | `results/survey_power_notes.json` | the same hurdles per 5 and 21 sessions, with one round trip of costs; Holm t-thresholds for our block counts |
| `code/forecast_value.py` | `results/forecast_value.csv` | the most growth a calibrated forecast of a given R^2 can add by switching stock to fund, or stock to cash |
| `code/survey_counts.py` | `results/survey_counts.json` | DEV/HOLDOUT session counts and how many 2x funds have actual prices in each |

---

## 1. Bottom line

1. **What was reviewed.** 25 candidates from GitHub and the papers behind them:
   - gradient boosting: qlib LightGBM on Alpha158
   - recurrent, attention and graph nets: qlib ALSTM, TRA and HIST; Deep Momentum Networks; Momentum Transformer
   - reinforcement learning: FinRL ensemble; Zhang, Zohren and Roberts
   - regime models: the Statistical Jump Model and Gaussian HMM / Markov switching
   - volatility forecasts used to size leverage: HAR/GARCH; RF/XGBoost in a 2025 Lund thesis; a CNN-LSTM vol-target; Moreira-Muir
   - ML returns and volatility plugged into Merton's rule: Pinelis and Ruppert
   - time-series foundation models: Chronos, TimesFM, Moirai, Lag-Llama, Kronos
   - 200-day trend rules for leveraged funds: Gayed and Bilello; FinLab; sma200-bt
   - meta-labeling, and a handful of hobby repos
2. **No published study shows that ML beats simple rules for timing leveraged ETFs, out of sample and after costs.**
   - The only direct test lost. The Lund thesis (2025) used RF/XGBoost volatility forecasts to choose 1x, 1.5x or 2x on OMXS30, 2022-2025. It returned 25.57% and 25.87% a year against 30.03% for a static 2x, with Sharpe 0.88 and 0.85 against 0.93.
   - Positive out-of-sample, after-cost evidence exists only next door:
     - Pinelis and Ruppert: random-forest return and volatility forecasts fed into a Merton weight of 0-150%, monthly, on the US market index, 1989-2019. Sharpe 0.73 vs 0.57. Alpha 3.37%/yr (SE 1.42), and 3.11% at 10 bp.
     - The Statistical Jump Model: 0/1 risk-off on the S&P 500, 1990-2023, 10 bp costs, one-day delay. Sharpe 0.68 vs 0.48 for buy and hold, and 0.54 for an HMM.
   - Neural nets trained to trade lose their edge at about 2-3 bp of cost (Deep Momentum Networks, Momentum Transformer).
   - Zero-shot foundation models have negative out-of-sample R^2 on daily US stock returns: Chronos-large -1.37%, TimesFM-500M -2.80% (Rahimikia, Ni and Wang).
3. **The finance theorems now generate the strategy.** This answers criticism (1).
   - Each ML model must output a drift mu-hat and a variance sigma^2-hat for the next h sessions.
   - Kelly/Merton growth optimality turns those into a target exposure mu/sigma^2.
   - The daily-reset fund identity then chooses cash, stock or the 2x fund.
   - With the 25% name cap and the measured all-in fund cost c = 11.8%/yr, holding the +2x fund beats holding the stock only if mu > c + 1.5 w sigma^2. At sigma 75% that is 32.89%/yr, or 0.75% per 5-session trade after one round trip of costs.
4. **How good the forecast must be.**
   - Suppose a forecast is perfectly calibrated, explains R^2 of 5-session return variance, the average drift is 20%/yr and sigma is 75%.
     - At R^2 = 0.5% it can add at most 1.25%/yr of log growth by switching into the fund, plus 1.93%/yr by switching to cash.
     - At R^2 = 0.1% the gains fall to 0.08% and 0.31%.
   - Published daily single-stock R^2 is around zero or negative, so the prior is low. The value, if any, is more likely in the risk-off (cash) switch than in the 2x fund.
5. **Recommended for test** (7 ids, all of different kinds):
   - `jump_model_sjm`
   - `qlib_lgb_alpha158`
   - `har_garch_kelly_leverage`
   - `pinelis_ruppert_rf_merton`
   - `dmn_sharpe_lstm`: the Linear-Sharpe and MLP-Sharpe variants, written in numpy
   - `gayed_bilello_lrs_200dma`: the baseline every ML model must beat
   - `chronos_bolt`: a zero-shot kill test, run only if the owner approves a CPU-only torch wheel from download.pytorch.org, which is not PyPI
6. **Limits of this machine and this data.**
   - torch, lightgbm and xgboost are not installed. torch from PyPI pulls about 1.75 GB of CUDA wheels, an estimated 3-4 GB installed, which is over the 2 GB budget.
   - DEV has 875 sessions and HOLDOUT has 356.
   - Only 26 single-stock +2x/-2x funds (21 long, 5 inverse; on 10 stocks) have at least 250 sessions of actual closes inside DEV. So DEV fund results will be mostly synthetic and must be flagged.
   - HOLDOUT has 16 independent 21-session blocks. An always-in-market strategy must show mean/SD >= 0.78 per block to pass the first Holm step out of 7 tests.

---

## 2. The owner's two criticisms and where this survey answers them

| criticism | answer in this round |
|---|---|
| (1) The finance theorems were used only as costs and test corrections, not to generate strategies | Section 3. The ML models produce the inputs (mu-hat, sigma^2-hat). Kelly/Merton growth optimality produces the exposure. The daily-reset fund identity produces the vehicle and the break-even hurdles. The same identity tells which model outputs matter (drift and variance over the holding horizon, not up/down accuracy), what loss to train on (log growth or Sharpe with costs inside), and when the inverse fund can ever be right. |
| (2) No ML models from GitHub were searched for or tested on the leveraged-fund problem | Sections 4-6. There are 25 candidates with links, claimed results, red flags, licenses, feasibility here, and a reimplementation recipe. Section 8 is the test plan for 7 of them, run under the round's DEV/HOLDOUT rules. Following the brief, no GitHub code is executed: each method is reimplemented from its paper and code. |

---

## 3. The decision math every ML model must feed

### 3.1 Growth of a capped position

Notation:
- w <= 0.25 is the book fraction in one name.
- L is the vehicle's leverage: 0 = cash, 1 = stock, 2 = +2x fund, -2 = -2x fund.
- mu and sigma are the stock's annual arithmetic drift and volatility.
- c is the all-in fund cost measured in the prior round: 11.8%/yr for +2x and 14.9%/yr for -2x.

A daily-reset fund has drift L mu - c and variance L^2 sigma^2. The book's log growth (the continuous-time Kelly/Merton approximation) is

    g(w, L) = w (L mu - c) - 1/2 (w L)^2 sigma^2

This is equivalent to the prior round's drift identity: fund log return = L x stock log return - L(L-1)/2 sigma^2 - c.

- Growth-optimal (Kelly/Merton) exposure is e* = w L = mu / sigma^2. With risk aversion gamma it is mu / (gamma sigma^2), which is Pinelis and Ruppert's rule.
- Hurdles at w = 0.25, from `results/vehicle_breakeven.csv`:
  - stock beats cash if mu > w sigma^2 / 2
  - fund beats cash if mu > c/2 + w sigma^2
  - fund beats stock if mu > c + 1.5 w sigma^2
  - -2x fund beats cash if mu < -(c_inv/2 + w sigma^2)

| sigma (annual) | Kelly exposure, mu 20% | Kelly exposure, mu 50% | stock 25% beats cash if mu > | +2x fund 25% beats cash if mu > | +2x fund 25% beats stock 25% if mu > | -2x fund 25% beats cash if mu < |
|---|---|---|---|---|---|---|
| 30% | 2.22 | 5.56 | 1.12% | 8.15% | 15.17% | -9.70% |
| 50% | 0.80 | 2.00 | 3.12% | 12.15% | 21.18% | -13.70% |
| 75% | 0.36 | 0.89 | 7.03% | 19.96% | 32.89% | -21.51% |
| 100% | 0.20 | 0.50 | 12.50% | 30.90% | 49.30% | -32.45% |

The table below gives the same hurdles for a 5-session event trade bought from cash. It adds one round trip of costs (stock 5 bp per side, fund 10 bp per side), from `results/survey_power_notes.json`:

| sigma (annual) | stock beats cash if mu_5 > | +2x fund beats cash if mu_5 > | +2x fund beats stock if mu_5 > | -2x fund beats cash if mu_5 < |
|---|---|---|---|---|
| 30% | 0.12% | 0.26% | 0.40% | -0.29% |
| 50% | 0.16% | 0.34% | 0.52% | -0.37% |
| 75% | 0.24% | 0.50% | 0.75% | -0.53% |
| 100% | 0.35% | 0.71% | 1.08% | -0.74% |

What the tables say:
- At the volatilities typical of single stocks with 2x funds (50-100%), the Kelly exposure for a 20%/yr drift is 0.20-0.80. A 2x fund at the 25% cap gives 0.50 of exposure, so it is growth-optimal only when the forecast drift is high relative to the forecast variance.
- Choosing the fund is therefore a joint bet that mu-hat is large and sigma-hat is small.
- The -2x fund needs a forecast drift below about -21%/yr at sigma 75% just to beat cash. That fits the prior round's finding that every inverse-fund strategy lost.
- The prior round's R1 signal had +2.8% per trade on the stock. It still compounded worse through the fund because the post-drop variance is huge. In this algebra the sigma^2 term dominates.

### 3.2 What a forecast is worth

Setup for `results/forecast_value.csv`:
- The true 5-session drift varies around an average of 20%/yr. A calibrated forecast with explained share R^2 has a standard deviation of sqrt(R^2) x sigma_5 around that average.
- The rule switches from "always hold the stock at 25%" to the fund when mu_5 exceeds the fund hurdle, and to cash when mu_5 falls below the stock hurdle.
- Each switch is charged a full round trip: stock to fund to stock costs 30 bp, stock to cash to stock costs 10 bp.

| sigma (annual) | R2 of 5-session forecast | forecast SD per 5 sessions | fund hurdle per 5 sessions | share of periods in fund | gain from fund switching (%/yr, log, whole book) | share of periods in cash | gain from cash switching (%/yr) |
|---|---|---|---|---|---|---|---|
| 50% | 0.1% | 0.22% | 0.72% | 7.3% | 0.09 | 2.5% | 0.03 |
| 50% | 0.5% | 0.50% | 0.72% | 25.8% | 0.98 | 19.1% | 0.66 |
| 50% | 1.0% | 0.70% | 0.72% | 32.3% | 1.87 | 26.8% | 1.45 |
| 50% | 2.0% | 1.00% | 0.72% | 37.3% | 3.23 | 33.1% | 2.74 |
| 75% | 0.1% | 0.33% | 0.95% | 4.8% | 0.08 | 14.2% | 0.31 |
| 75% | 0.5% | 0.75% | 0.95% | 22.8% | 1.25 | 31.6% | 1.93 |
| 75% | 1.0% | 1.06% | 0.95% | 29.9% | 2.53 | 36.8% | 3.36 |
| 75% | 2.0% | 1.49% | 0.95% | 35.5% | 4.52 | 40.5% | 5.47 |
| 100% | 0.1% | 0.45% | 1.28% | 2.4% | 0.05 | 28.8% | 1.01 |
| 100% | 0.5% | 1.00% | 1.28% | 18.8% | 1.30 | 40.1% | 3.59 |
| 100% | 1.0% | 1.41% | 1.28% | 26.6% | 2.87 | 43.0% | 5.62 |
| 100% | 2.0% | 1.99% | 1.28% | 32.9% | 5.43 | 45.0% | 8.52 |

These are upper bounds: an oracle with that R^2 and no estimation error. A fitted model gives up part of this, and an overfit one can make it negative. Per $10,000 of book, 1.25%/yr is about $125 a year.

For scale, out-of-sample R^2 reported in the literature:
- Pinelis and Ruppert's monthly index return forest: 0.52%.
- Rahimikia et al., daily US stocks: CatBoost -0.10% on average, Chronos-large -1.37%.

### 3.3 Rules this imposes on any ML model we test

1. **Targets.** The targets are mu_h and sigma^2_h over the holding horizon (h = 5 or 21 sessions), scored out of sample:
   - for mu: R^2 against a zero forecast and against a trailing-mean forecast
   - for sigma^2: QLIKE loss against EWMA
   - Classification accuracy is not enough. A 64.52% directional hit rate came with only 0.52% R^2 in Pinelis and Ruppert.
2. **Decision.**
   - exposure e = clip(k mu-hat / sigma^2-hat, 0, 0.5), with k = 0.5 (half Kelly), pre-declared
   - e <= 0.25: hold the stock at weight e
   - e > 0.25: hold the +2x fund at weight e/2, but only if mu-hat > c + 1.5 w sigma^2-hat; otherwise hold the stock at 0.25
   - the -2x fund is excluded from the primary arm and reported separately
3. **Shrinkage.** Shrink mu-hat before sizing. The prior round's Kelly shrink factor 1 - 1/t^2 is one option; the model's own out-of-sample R^2 is another.
4. **Costs inside training.** A model that outputs positions directly (Deep Momentum Networks style) must be trained on returns net of costs, as in DMN equation 35.

---

## 4. Evidence: does ML beat simple rules for leveraged-fund timing?

**Answer: no published, out-of-sample, cost-inclusive evidence specific to leveraged ETFs was found.** The closest items, with what each actually shows:

**Direct tests of leveraged-fund timing with ML**
- **Andersson and Grahm, Lund University thesis, Aug 2025.**
  [pdf](http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf)
  - Method: RF and XGBoost forecast next-day |r| on OMXS30 and choose 1x, 1.5x or 2x through log-growth break-even variances of 0.5714 mu and 0.80 mu.
  - Training data 2012 to 2022; test 2022 to 2025, about 650 days.
  - Result: RF 25.57%/yr and XGB 25.87%/yr against static 2x 30.03%. Sharpe 0.88 and 0.85 against 0.93 (index 1.07). Maximum drawdown 23.47% and 23.21% against 23.91%. The models picked 2x on 83% (RF) and 78% (XGB) of days.
  - Verdict: negative.
  - Our check: the thesis sets sigma^2 = |r-hat|^2. For Gaussian returns, E|r|^2 = (2/pi) sigma^2 = 0.6366 sigma^2 (`results/survey_power_notes.json`), so its variance forecasts run about 36% low. That pushes the rule toward 2x.
- **QuantConnect, CNN-LSTM volatility target on QQQ/TLT (unlevered).**
  [page](https://www.quantconnect.com/research/20371/volatility-targeted-qqq-tlt-rotation-with-a-multi-scale-cnn-lstm-forecast/p1)
  - Sharpe 0.644 against 0.591 for QQQ. No costs; a single backtest; better in only 6 of 14 crisis windows.
- **Hobby repositories for TQQQ and QQQ.** None reports a holdout. See `hobby_tqqq_ml_repos`, the [hansen QQQ HMM page](https://hansenvalueinvesting.github.io/qqq-hmm/) (its CAGR, maximum drawdown and Sharpe fields are placeholders) and [brayvid/trading-algorithm](https://github.com/brayvid/trading-algorithm) (parameters tuned in sample).

**Adjacent problems with positive out-of-sample evidence**
- **Pinelis and Ruppert, "Machine learning portfolio allocation", J. Finance and Data Science 8(1), 2022.**
  [arXiv 2003.00656](https://arxiv.org/abs/2003.00656)
  - Method: two random forests (monthly excess return; monthly volatility) feed weight = E[r] / (4 x variance), capped at 0-150%.
  - Data: market index; train 1927-57, validation 1958-88, out of sample 1989-2019.
  - Results:
    - Sharpe 0.73 vs 0.57; return 13.42% vs 11.21%; volatility 14.39% vs 14.57%
    - alpha 3.37%/yr (SE 1.42); 3.11% at 10 bp; break-even cost 132.16 bp
    - return-forest R^2 0.52%, directional accuracy 64.52%; volatility-forest R^2 0.5008
- **Shu, Yu and Mulvey, Statistical Jump Model, J. Asset Management 25(5), 2024.**
  [arXiv 2402.05272](https://arxiv.org/abs/2402.05272)
  - 0/1 risk-off, 10 bp per side, one-day delay, out of sample 1990-2023. Sharpe:
    - S&P 500: JM 0.68 vs buy and hold 0.48 vs HMM 0.54; maximum drawdown -26.6% vs -55.2%
    - DAX: 0.44 / 0.30 / 0.35
    - Nikkei: 0.31 / 0.12 / 0.19
  - Unlevered.
- **Gayed and Bilello, "Leverage for the Long Run", 2016 (not ML),** as summarized by [CXO Advisory](https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/).
  - 1928-2015: 2x when the S&P 500 is above its 200-day SMA, otherwise T-bills. Sharpe 0.51 vs 0.30 for buy and hold.
  - Leverage cost 1%/yr; switching costs ignored.
- **[FinLab](https://finlab.finance/en/blog/leveraged-etf-timing-backtest), 2017-01-04 to 2026-10-27,** with trades at the next close:
  - TQQQ with a QQQ 200-day MA: CAGR 45.1%, Sharpe 0.99 (0.98 at 0.1% per side), maximum drawdown -60.9%
  - QQQ: 20.9%, 0.95, -35.1%; TQQQ buy and hold: 39.6%, 0.84, -81.7%
  - No rule passed FinLab's own robustness test (7 of 9 neighbouring settings, both halves, after costs). In sample only.
- **Moreira and Muir (2017), volatility-managed portfolios.**
  [NBER w22208](https://econpapers.repec.org/RePEc:nbr:nberwo:22208)
  - Alpha 4.9%/yr for the market, and Sharpe up by about 25%.
  - Real-time caveats:
    - [Cederburg et al. (JFE 2020)](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117): the managed version wins in 53 of 103 equity portfolios. Feasible out-of-sample versions "generally earn lower certainty equivalent returns and Sharpe ratios" than unmanaged portfolios.
    - Barroso and Detzel (2021), as cited in the same search summary: no positive alphas after costs. We did not read the primary source.
- **Harvey et al. (2018), volatility targeting.** [summary](https://alphaarchitect.com/2019/05/22/volatility-targeting-improves-risk-adjusted-returns/): US equity Sharpe rises from 0.40 to 0.48-0.51.

**Adjacent problems with negative or neutral evidence**
- **Deep Momentum Networks.** Lim, Zohren and Roberts, 2019, [arXiv 1904.04912](https://arxiv.org/abs/1904.04912).
  - LSTM-Sharpe has Sharpe 2.804 before costs, but -5.313 at 10 bp.
  - With the turnover regularizer it has 0.912, against 0.628 for long only and 0.861 for sign of returns.
  - Without the regularizer it beats benchmarks only up to 2-3 bp of cost.
- **Momentum Transformer.** Wood et al., [arXiv 2112.08534](https://arxiv.org/abs/2112.08534).
  - 2015-2020, as costs rise from 0 to 3 bp: TFT Sharpe 1.71 -> -0.37, TFT-CPD 2.00 -> -0.35, LSTM 0.82 -> -1.05.
- **Fischer and Krauss (2018).** [EJOR 270(2)](https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669). An LSTM on S&P 500 constituents earned 0.46%/day before costs, and returns are about zero after costs from 2010.
- **Krauss, Do and Huck (2017).** [EJOR 259(2)](https://econpapers.repec.org/RePEc:eee:ejores:v:259:y:2017:i:2:p:689-702). More than 0.45%/day before costs, with the same decay.
- **Avramov, Cheng and Metzker (2023).** [Management Science 69(5)](https://econpapers.repec.org/RePEc:inm:ormnsc:v:69:y:2023:i:5:p:2587-2619). ML payoffs fall about 62% without microcaps and deteriorate with costs.
- **Rahimikia, Ni and Wang.** [arXiv 2511.18578](https://arxiv.org/abs/2511.18578). Daily CRSP data, out of sample 2001-2023.
  - Zero-shot out-of-sample R^2: Chronos-large -1.37%, TimesFM-500M -2.80%.
  - CatBoost averages -0.10%; its best Sharpe, 6.79, is gross of costs.
  - "Off-the-shelf TSFMs generally perform poorly."
- **Upadhyay (2026).** [arXiv 2611.12141](https://arxiv.org/abs/2611.12141). Preregistered, intraday NQ/ES. 0 of 160 cells beat the no-change forecast; Hansen SPA p = 1.000.
- **Noguer i Alonso and Franklin (2026).** [arXiv 2606.27100](https://arxiv.org/abs/2606.27100). Five US stocks. Diebold-Mariano beats the random walk in only 2 of 10 tasks.
- **Kronos.** [arXiv 2508.02739](https://arxiv.org/abs/2508.02739). Small Nasdaq RankIC (0.0155-0.0191), but its pretraining runs to June 2024 and includes XNAS (details under `kronos`).
- **Goyal, Welch and Zafirov (2024).** [RFS 37(11)](https://ideas.repec.org/a/oup/rfinst/v37y2024i11p3490-3557..html). About half of the predictors that look good in sample fail out of sample.
- **Nagel (2025).** [BFI WP 2025-104](https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf). "Virtue of complexity" market timing is in effect volatility-timed momentum.
- **M6 competition.** [arXiv 2310.13357](https://arxiv.org/abs/2310.13357v1). Very few teams beat the benchmark consistently, on forecasts or on investment decisions.

**Facts about leveraged ETFs themselves that support the cost math**
- [Bianchi and Goldberg (2026)](https://arxiv.org/abs/2604.27287): the 2022-23 underperformance of S&P 2x and 3x ETFs is mostly compounding.
- [Hsieh et al. (2025)](https://arxiv.org/abs/2504.20116): leveraged ETFs gain under momentum and lose under mean reversion. So timing value lies in predicting trend persistence, which is what trend rules and regime models target.
- [Forsyth, van Staden and Li (2025)](https://arxiv.org/abs/2506.19200): leveraged ETFs suit dynamic de-risking strategies, not static holding.
- Goyle and Revtsov, [SSRN 7325618](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7325618): option-implied variance improves forecasts of leveraged-ETF drag. Search-snippet R^2 values were 0.352 at 5 days, 0.184 at 22 days and -0.204 at 66 days. The page returned 403, so this is unverified.

**Conclusion.** The prior for ML timing of single-stock 2x funds is low. Each model has to beat holding the stock at 25%, and the 200-day rule, out of sample after costs, and the holdout has little power (section 8).

---

## 5. Candidate table

Fields: kind; what it predicts and over what horizon; claimed result (quoted, see section 6); main red flags; license; whether a faithful reimplementation is feasible here (CPU, 4 cores, 15 GB RAM, about 7 GB disk, no torch). **Bold ids are recommended for test.**

| id | kind | predicts (horizon) | claimed result | main red flags | license | feasible here |
|---|---|---|---|---|---|---|
| **jump_model_sjm** | unsupervised regime model | bull/bear state (daily, 1-day delay) | S&P 500 Sharpe 0.68 vs 0.48 B&H vs 0.54 HMM, 1990-2023, 10 bp | unlevered indices; 3000-day training; authors' own method; few switches | Apache-2.0 | yes (numpy) |
| **qlib_lgb_alpha158** | GBDT (LightGBM) | cross-sectional next-day return rank (t+1 to t+2) | CSI300 2017-2020: IC 0.0448, excess AR 9.01%, IR 1.0164 | China A-shares; excess over index, not absolute; label neutralized so it is not timing; tuned hyperparameters | MIT | yes (sklearn HGB as stand-in) |
| **har_garch_kelly_leverage** | econometric volatility forecast + Kelly/Merton sizing | 5/21-session variance | volatility is forecastable; vol-timing helps Sharpe (Moreira-Muir, Harvey) | needs a drift input; real-time vol-managed gains are weak (Cederburg) | arch NCSA, statsmodels BSD-3 | yes |
| **pinelis_ruppert_rf_merton** | random forests + Merton allocation | monthly excess return and volatility | Sharpe 0.73 vs 0.57, alpha 3.37%/yr, 3.11% at 10 bp, 1989-2019 OOS | monthly index; macro predictors not on disk; one study | paper (no code) | yes (adapted features) |
| **dmn_sharpe_lstm** | neural net with Sharpe loss | position in (-1, 1) (daily) | LSTM Sharpe 2.804 gross; 0.912 with turnover regularizer vs 0.628 long-only at 10 bp | futures; shorts; collapses with costs; heavy tuning | MIT (repo) | Linear/MLP yes (numpy); LSTM no |
| **gayed_bilello_lrs_200dma** | trend rule (non-ML baseline) | above/below 200-day SMA (daily) | 2x SMA200 Sharpe 0.51 vs 0.30, 1928-2015; TQQQ 200MA CAGR 45.1%, 2017-2026 | switching costs ignored; in-sample; long-run index data | paper / article | yes |
| **chronos_bolt** | pretrained TSFM (zero-shot) | quantiles of the next h values | US daily R^2 -1.37% (Chronos-large); XNAS RankIC 0.0030 | pretraining overlap must be checked; negative R^2; needs torch | Apache-2.0 | no (only with an approved CPU torch wheel) |
| hmm_gaussian_regime | hidden Markov regime model | high/low-vol state (daily) | S&P 500 Sharpe 0.54 vs 0.48, turnover 141%/yr (JM paper benchmark) | high turnover; smoothed probabilities would leak the future | hmmlearn BSD; statsmodels BSD-3 | yes (statsmodels) |
| moreira_muir_vol_managed | volatility-managed rule (non-ML baseline) | none (exposure = c / previous variance) | market alpha 4.9%/yr, Sharpe +25% | full-sample scaling constant; weak in real time and after costs | paper | yes |
| lund_rf_xgb_vol_leverage | RF/XGB volatility forecast -> discrete leverage | next-day abs(return) | lost to static 2x: 25.57%/25.87% vs 30.03%/yr | single index; 650-day test; variance proxy biased low | thesis (no code) | yes |
| qc_cnn_lstm_vol_target | CNN-LSTM volatility forecast -> vol targeting | log mean Parkinson vol, next 22 bars | Sharpe 0.644 vs 0.591 | no costs; one backtest; modest edge | QuantConnect page (none stated) | no (torch) |
| sma200_bt | leveraged-ETF simulator + 200-day filter | none (simulator) | synthetic TQQQ 21.46x vs actual 20.41x, 2015-2024 | no strategy results; needs a T-bill series | MIT | yes (formula) |
| finrl_ensemble_drl | deep RL ensemble (PPO/A2C/DDPG) | trades in Dow 30 stocks (daily) | Sharpe 1.30 vs DJIA 0.47, 2016-2020, 0.1% cost | 2016 constituents used from 2009; threshold unstated; RL sample size | MIT | no (torch, SB3) |
| zzr_drl_futures | deep RL (DQN/PG/A2C) | discrete/continuous futures positions | beats TSMOM "despite heavy transaction costs" (abstract) | futures; no code; no holdout | paper | no |
| momentum_transformer_cpd | transformer + changepoint features, Sharpe loss | position (daily) | Sharpe 2.62 (TFT-CPD) vs 1.03 TSMOM, 1995-2020; below zero at 3 bp | negative after small costs; TensorFlow + GP | MIT | no |
| qlib_alstm | attention LSTM | cross-sectional next-day return | Alpha360: IC 0.0497, IR 0.8651 | China; below LightGBM IR in qlib's own table; torch | MIT | no |
| qlib_tra | temporal routing adaptor | cross-sectional next-day return | IC 0.053 -> 0.059 (ALSTM -> +TRA); Sharpe 0.897 -> 0.885 | small and mixed gains; NaN losses; torch | MIT | no |
| qlib_hist | graph net over concepts | cross-sectional next-day return | Alpha360: IC 0.0522, IR 1.3726 | needs a stock-to-concept matrix (China); torch; no license | none shown | no |
| timesfm | pretrained TSFM (+ finance fine-tune) | next h values | US daily R^2 -2.80%; fine-tuned Sharpe 1.68 vs 0.42 (self-reported) | negative zero-shot; proprietary fine-tune data; non-commercial weights | Apache-2.0 (code); fin weights CC BY-NC-SA 4.0 | no (torch or jax) |
| moirai | pretrained TSFM | next h values | XNAS RankIC 0.0007 (Moirai-L) | research-only weights; near-zero signal | Apache-2.0 code; weights CC-BY-NC-4.0 | no |
| lag_llama | pretrained probabilistic TSFM | next h values | no stock-return evidence found | GitHub-only install | Apache-2.0 | no |
| kronos | pretrained K-line foundation model | future OHLCV | XNAS RankIC 0.0155-0.0191; CSI AER 20.84%, IR 1.6491 | pretraining to June 2024 includes XNAS; GitHub-only code; large model not released | MIT | no |
| meta_labeling_hudson_thames | secondary classifier for bet sizing | P(primary signal profitable) | improved precision, mostly on synthetic data | helps only with new information; small samples; no license | none shown | yes (sklearn) |
| hobby_lstm_repos | LSTM price predictors | next price | "accuracy 95.693%" (undefined metric) | 30-day test; no costs; price-level persistence illusion | Apache-2.0 / AGPL-3.0 | no (not worth it) |
| hobby_tqqq_ml_repos | TQQQ ML/rule repos | trend regime / MA crossovers | none (ktwu01); CAGR 32%, MDD 58.2%, tuned in sample (brayvid) | no OOS; license conflict; tuned on the test period | MIT vs GPL-3.0 conflict; none | no |

---

## 6. Candidate details and reimplementation recipes

### 6.0 Common harness (H), used by every recipe

- **Universe U.** Underlyings in `letf_pairs.csv` with full DEV coverage in `panel_ndx_letf.parquet`: 121 names (`results/survey_counts.json`).
  - Stock returns use `adj_close`.
  - Fund returns use actual fund closes, adjusted for splits (compare `close` against `adj_close` and `stock_splits`; respect `leverage_change_date`).
  - Where a fund did not trade, use a synthetic daily-reset fund. Its daily simple return is L x R_stock - c/252, with c = 11.8%/yr (+2x) or 14.9%/yr (-2x). Flag it and report it separately.
- **Clock.** Features at close t. Trade at close t (the default convention) and, as a robustness row, at close t+1 (the Statistical Jump Model paper's one-day delay). Costs: 5 bp per side for stock, 10 bp per side for funds.
- **Walk-forward.** Expanding window from 2022-01-03; first fit after 252 sessions; refit every 21 sessions unless the recipe says otherwise. Every prediction is out of sample. No session after 2025-06-30 is touched until the single HOLDOUT read.
- **Decision.** Section 3.3: half-Kelly exposure capped at 0.5; vehicle chosen by the hurdles. The inverse arm is reported separately and is not part of the primary test.
- **Benchmarks.** B0 cash. B1 stock at 25% always. B2 +2x fund at 25% always. B3 the 200-day rule (`gayed_bilello_lrs_200dma`).
- **Primary statistic.**
  1. For each name and each non-overlapping 21-session block, take log growth of the book (model) minus log growth of the book (B1).
  2. Average across names within each block.
  3. Compute t from the block series. The block, not the name, is the episode.
  - Also report: annual log growth per $10,000, Sharpe, maximum drawdown, turnover, and the forecast scores (R^2, QLIKE).

### 6.1 jump_model_sjm (recommended)

- **Source.** Shu, Yu and Mulvey, "Downside risk reduction using regime-switching signals: a statistical jump model approach", J. Asset Management 25(5), 2024.
  - Paper: [arXiv 2402.05272](https://arxiv.org/abs/2402.05272); [journal record](https://ideas.repec.org/a/pal/assmgt/v25y2024i5d10.1057_s41260-024-00376-x.html)
  - Code: [github.com/Yizhan-Oliver-Shu/jump-models](https://github.com/Yizhan-Oliver-Shu/jump-models) (Apache-2.0; PyPI `jumpmodels` 0.1.1); core file [jumpmodels/jump.py](https://raw.githubusercontent.com/Yizhan-Oliver-Shu/jump-models/master/jumpmodels/jump.py)
- **Claimed (Table 4, out of sample 1990-2023, 10 bp, one-day delay).**

  | index | B&H return / vol / Sharpe / MDD | HMM | JM | JM turnover |
  |---|---|---|---|---|
  | S&P 500 | 10.2% / 18.2% / 0.48 / -55.2% | 8.5% / 11.3% / 0.54 / -28.9% | 11.2% / 13.1% / 0.68 / -26.6% | 44%/yr (HMM 141%) |
  | DAX | 6.8% / 22.1% / 0.30 / -72.7% | 6.4% / 14.0% / 0.35 / -40.5% | 8.6% / 16.4% / 0.44 / -39.4% | 170% (HMM 246%) |
  | Nikkei 225 | 0.8% / 23.4% / 0.12 / -79.1% | 2.5% / 16.0% / 0.19 / -48.6% | 4.7% / 17.1% / 0.31 / -45.3% | 72% (HMM 290%) |

- **Method as published.**
  - Features (Table 2), all exponentially weighted, computed on daily excess returns: downside deviation with halflife 10; Sortino ratio with halflife 20; Sortino ratio with halflife 60.
  - Training window 3000 days, refit every 6 months.
  - The jump penalty lambda is chosen monthly as the value with the highest Sharpe of the 0/1 strategy (one-day delay, 10 bp) over an 8-year validation window. The paper shows lambda = 0, 5, 15, 35, 70 and 150 as examples and uses 50 in its figures; it does not state the full grid.
  - Allocation: 100% index or 100% T-bills.
- **Algorithm (from jump.py).**
  - Objective: sum over t of 1/2 ||x_t - theta_{s_t}||^2, plus lambda x sum over t of 1[s_t != s_{t-1}].
  - Fit by coordinate descent: alternate (i) a dynamic-programming state solve, with V_t(k) = loss_t(k) + min_j (V_{t-1}(j) + lambda 1[j != k]) and backtracking, and (ii) centroid = mean of x_t in each state.
  - n_init 10 (k-means++), max_iter 1000, tol 1e-8, n_components 2. States are sorted by cumulative return.
  - Online prediction takes argmin_k V_t(k) of the forward pass, with no backtracking, so there is no look-ahead.
- **Red flags.**
  - Unlevered indices.
  - A 3000-day training window and an 8-year validation window are impossible on our 875 DEV sessions.
  - Few switches, so few independent episodes.
  - The method is evaluated only by its authors.
  - It has never been tested on single stocks or 2x funds.
- **Reimplementation (numpy + pandas).**
  1. Per name, with r = daily log return (cash = 0):
     - DD10 = sqrt(EWM_hl10(min(r, 0)^2))
     - SR20 = EWM_hl20(r) / sqrt(EWM_hl20(min(r, 0)^2))
     - SR60 = the same with halflife 60
     - Standardize each feature with the training-window mean and SD.
  2. Short-data adaptation: fit shared centroids on the pooled, standardized features of all names in U (K = 2), with an expanding window and a refit every 126 sessions. Run the DP per name.
  3. lambda grid {0, 5, 15, 35, 70, 150}. Choose lambda every 21 sessions by the Sharpe of the 0/1 stock rule over the trailing 504 sessions (one-day delay, costs).
  4. Trading:
     - Primary (faithful): bull = hold the stock at 25%; bear = cash.
     - Variant (feeds H): bull plus the section 3.3 fund condition, using the state's conditional mean return as mu-hat and HAR sigma^2-hat, = +2x fund at 25%.
  5. Comparator: `hmm_gaussian_regime`, using the paper's settings where possible.
- **Feasible here:** yes. CPU cost is trivial.

### 6.2 qlib_lgb_alpha158 (recommended)

- **Source.**
  - [Microsoft qlib benchmarks](https://github.com/microsoft/qlib/tree/main/examples/benchmarks) (MIT)
  - Config: [workflow_config_lightgbm_Alpha158.yaml](https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml)
  - Features: [qlib/contrib/data/loader.py](https://raw.githubusercontent.com/microsoft/qlib/main/qlib/contrib/data/loader.py)
  - Label and processors: [qlib/contrib/data/handler.py](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/handler.py)
- **Claimed.** From the benchmark README: CSI300, 20 seeds, test 2017-01-01 to 2020-08-01; annualized excess return over the index after costs.

  | model (dataset) | IC | RankIC | AR | IR | MDD |
  |---|---|---|---|---|---|
  | LightGBM (Alpha158) | 0.0448 | 0.0469 | 0.0901 | 1.0164 | -0.1038 |
  | Linear (Alpha158) | 0.0397 | - | 0.0692 | 0.9209 | - |
  | MLP (Alpha158) | - | - | 0.0895 | 1.1408 | - |
  | DoubleEnsemble (Alpha158) | - | - | 0.1158 | 1.3432 | - |

  In qlib's own table a linear model gets most of LightGBM's IR, and the MLP beats it.
- **Method as published.**
  - Label `Ref($close,-2)/Ref($close,-1) - 1`, the return from the t+1 close to the t+2 close, cross-sectionally z-scored per date (learn processors DropnaLabel and CSZScoreNorm). Alpha158 applies no feature processors by default.
  - Segments: train 2008-01-01 to 2014-12-31, valid 2015-2016, test 2017-01-01 to 2020-08-01.
  - LGBModel: loss mse, learning_rate 0.2, colsample_bytree 0.8879, subsample 0.8789, lambda_l1 205.6999, lambda_l2 580.9768, max_depth 8, num_leaves 210.
  - Strategy: TopkDropout (topk 50, n_drop 5), deal price close, open cost 0.0005, close cost 0.0015, min cost 5, limit 0.095.
- **Red flags.**
  - China A-shares only. Old test window.
  - Hyperparameters published without a search protocol, so they may have been tuned with test knowledge.
  - The label is market-neutralized, so the model ranks stocks and does not time one stock.
  - Top-50 portfolios cannot be held in a one-name account.
- **Reimplementation.**
  - **Features.** The 158 Alpha158 features per name/day, copied formula by formula from loader.py:
    - 9 k-bar features: KMID, KLEN, KMID2, KUP, KUP2, KLOW, KLOW2, KSFT, KSFT2.
    - OPEN0, HIGH0, LOW0, VWAP0. There is no VWAP on disk: use (H+L+C)/3 and flag it.
    - 29 rolling operators for d in {5, 10, 20, 30, 60}: ROC, MA, STD, BETA, RSQR, RESI, MAX, MIN, QTLU, QTLD, RANK, RSV, IMAX, IMIN, IMXD, CORR, CORD, CNTP, CNTN, CNTD, SUMP, SUMN, SUMD, VMA, VSTD, WVMA, VSUMP, VSUMN, VSUMD. For example, ROC_d = Ref(close, d)/close, MA_d = Mean(close, d)/close, RSV_d = (close - Min(low, d)) / (Max(high, d) - Min(low, d) + 1e-12). BETA, RSQR and RESI are rolling OLS on time.
    - 9 + 4 + 29 x 5 = 158.
  - **Model.** sklearn `HistGradientBoostingRegressor(learning_rate=0.2, max_depth=8, max_leaf_nodes=210, l2_regularization=580.9768, max_features=0.8879, early_stopping=True)`.
    - sklearn has no L1 penalty and no row bagging, so this approximates LightGBM. Flag it, or install `lightgbm` 4.7.0 from PyPI (a 3,476,028-byte wheel; it also needs narwhals) if the team wants exactness; that fits the PyPI-only rule.
    - Use a fixed validation segment for early stopping, not a random fraction.
  - **Faithful test.** Daily IC and RankIC across the 121 names, walk-forward (refit every 63 sessions, last 126 training sessions as validation). Report IC with t from 21-session blocks.
  - **Variant for our decision chain.**
    - Label = forward 5-session log return of the stock, not neutralized.
    - Add market features: QQQ and SMH trailing returns, VIX level and 5-day change from `vix_closes()`.
    - Output mu-hat_5 and feed H with HAR sigma^2-hat.
    - Gate: pooled out-of-sample R^2 > 0 against the zero forecast with a block-bootstrap 95% interval above 0. Otherwise stop.
- **Feasible here:** yes. 121 names x 875 days x 158 features = 16,728,250 cells, which is fine in RAM.

### 6.3 har_garch_kelly_leverage (recommended)

- **Source.**
  - HAR: Corsi (2009), [doi 10.1093/jjfinec/nbp001](https://doi.org/10.1093/jjfinec/nbp001)
  - Library: [arch](https://github.com/bashtage/arch) (NCSA per PyPI; 9.0.0 installed; [HARX docs](https://arch.readthedocs.io/en/latest/univariate/mean.html))
  - Volatility-managed exposure: [Moreira and Muir](https://econpapers.repec.org/RePEc:nbr:nberwo:22208); [Harvey et al. summary](https://alphaarchitect.com/2019/05/22/volatility-targeting-improves-risk-adjusted-returns/)
  - Break-even leverage from a volatility forecast: [Lund thesis](http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf)
- **Claimed.** Volatility is persistent and forecastable. Vol-managed equity exposure raised the market's Sharpe by about 25% (Moreira-Muir) and from 0.40 to 0.48-0.51 (Harvey et al.). The real-time evidence is weaker (Cederburg et al.).
- **Red flags.**
  - A variance forecast alone does not give the drift; Kelly needs mu-hat, which must be pre-declared.
  - Daily range-based variance is noisy.
  - Earnings days create jumps (use the earnings file to flag them).
- **Reimplementation.**
  - **Daily variance proxy.** Parkinson range plus the overnight gap: RV_t = (ln H_t/L_t)^2 / (4 ln 2) + (ln O_t/C_{t-1})^2.
  - **HAR.** y_t = mean(RV_{t+1..t+h}) for h = 5 and 21. Regress log y_t on log RV_t, log mean(RV_{t-4..t}) and log mean(RV_{t-20..t}) by OLS (statsmodels), per name, with an expanding window of at least 252 sessions and a refit every 21. Back-transform with exp(fit + s^2/2).
  - **GARCH.** `arch_model(100*r, mean='Constant', vol='GARCH', p=1, q=1, dist='t')`; sum the h-step variance forecasts.
  - **EWMA benchmark.** RiskMetrics with lambda 0.94.
  - **Score.** QLIKE (RV/f - ln(RV/f) - 1) and a Mincer-Zarnowitz regression against EWMA.
  - **Sizing.**
    - mu-hat is pre-declared as 0.5 x the pooled trailing 756-session mean daily return of U, floored at 0. It is the same for all names; no timing information.
    - e = clip(0.5 x mu-hat / sigma^2-hat, 0, 0.5), then the vehicle rule.
  - **This isolates the value of variance timing.** Compare against B1 and against `moreira_muir_vol_managed`.
- **Feasible here:** yes.

### 6.4 pinelis_ruppert_rf_merton (recommended)

- **Source.** Pinelis and Ruppert, "Machine learning portfolio allocation", J. Finance and Data Science 8(1), 35-54, 2022, [arXiv 2003.00656](https://arxiv.org/abs/2003.00656). No code release was found.
- **Claimed (1989-2019, gamma = 4).**
  - RF Optimal: return 13.42%, SD 14.39%, Sharpe 0.73, certainty-equivalent yield 9.17%, terminal wealth 45.53 per $1.
  - Buy and hold: 11.21%, 14.57%, 0.57, 6.77%, 22.90.
  - Alpha 3.37%/yr (SE 1.42), beta 0.57.
  - Alpha after costs: 3.34% at 1 bp, 3.11% at 10 bp, 3.01% at 14 bp; break-even 132.16 bp. With a 1.0 cap: 1.96% pre-cost, break-even 148.80 bp.
- **Method as published.**
  - Return forest: 11 Welch-Goyal predictors (dp, ep, bm, ntis, tbl, tms, dfy, infl, corpr, ltr, svar), the lagged excess return, and 1-3 month lags of net payout yield.
  - Volatility forest: similar predictors plus lags of realized monthly variance.
  - Weight = E[r]/(gamma x variance), capped at 0-150%. Monthly.
- **Red flags.**
  - Monthly, index-level, one study.
  - Our disk has none of the macro predictors, so a faithful replication is impossible. An adapted version is a new test, not a replication.
- **Reimplementation (adapted, pooled across U).**
  - **Features.**
    - Stock: trailing log returns over 5/21/63/126/252 sessions; Parkinson volatility over 5/21/63; distance from the 200-day SMA; drawdown from the 252-session high.
    - Market: QQQ and SMH trailing returns over 21/63; VIX level and 21-session change.
    - Calendar: sessions to the next earnings date (`earnings_nasdaq_2021_2027.parquet`).
  - **Targets.** Next-21-session excess log return, and next-21-session realized volatility (sqrt of mean RV).
  - **Models.** `RandomForestRegressor(n_estimators=500, max_features=1/3, min_samples_leaf in {50, 200, 1000})`, with min_samples_leaf chosen on a time-ordered validation block. The paper's tree settings were not reported in what we read.
  - **Schedule.** Refit every 21 sessions on an expanding window. Decisions on non-overlapping 21-session blocks, i.e. monthly rebalancing as in the paper.
  - **Weight.** e = clip(mu-hat / (4 sigma^2-hat), 0, 0.5) (the paper's gamma = 4; its 150% cap becomes our 0.5 exposure cap), then the vehicle rule.
- **Feasible here:** yes.

### 6.5 dmn_sharpe_lstm (recommended as the Linear-Sharpe and MLP-Sharpe variants)

- **Source.**
  - Lim, Zohren and Roberts, "Enhancing time series momentum strategies using deep neural networks", JFDS 2019, [arXiv 1904.04912](https://arxiv.org/abs/1904.04912)
  - Code: [kieranjwood/trading-momentum-transformer](https://github.com/kieranjwood/trading-momentum-transformer) (MIT; `mom_trans/deep_momentum_network.py`, `settings/hp_grid.py`)
- **Claimed.**
  - 88 futures, test 1995-2015, no costs: Sharpe 0.738 long only, 1.192 sign of returns, 0.976 MACD, 1.094 Linear-Sharpe, 1.383 MLP-Sharpe, 2.804 LSTM-Sharpe.
  - At c = 10 bp (Exhibit 8): long only 0.628, sign of returns 0.861, MACD 0.719, LSTM -5.313, LSTM with turnover regularizer 0.912.
- **Method.**
  - Inputs:
    - returns over 1, 21, 63, 126 and 252 days, each divided by sigma_t sqrt(k), where sigma_t is the ex-ante EWM standard deviation with a 60-day span
    - MACD signals for (8, 24), (16, 48) and (32, 96)
  - Output: X_t = tanh(f(x_t)).
  - Loss: -sqrt(252) x mean(R)/std(R) (the code's `SharpeLoss`), with R_t = sigma_tgt (X_t/sigma_t r_{t+1} - c |X_t/sigma_t - X_{t-1}/sigma_{t-1}|) (paper eq. 35), sigma_tgt = 15%.
  - Training: random search, 50 iterations, over dropout {0.1..0.5}, hidden {5..80}, minibatch {256..2048}, learning rate {1e-5..1}, max gradient norm {1e-4..10}. LSTM sequences of 63 steps; 90/10 train/validation split; early stopping; recalibrated every 5 years.
  - The repo's grid: hidden {5, 10, 20, 40, 80, 160}, dropout {0.1..0.5}, batch {64, 128, 256}, learning rate {1e-4..1e-1}, max gradient norm {0.01, 1, 100}.
  - Costs do not enter the repo's training loss (we checked `deep_momentum_network.py`). Only the paper's regularized variant uses them.
- **Red flags.** Futures, not single stocks. Uses shorts. Collapses at realistic costs unless regularized. Heavy hyperparameter search. TensorFlow/Keras code.
- **Reimplementation (numpy/scipy).**
  - **Features.** As above, per name, pooled. Optionally drop the 252-day feature to shorten warm-up; flag that.
  - **Long-only adaptation.** X_t = sigmoid(f(x_t)) in (0, 1), and exposure e_t = min(0.5, X_t x sigma_tgt/sigma_t), with sigma_tgt = 50%/yr for single stocks.
  - **Loss.** Negative Sharpe (or negative mean log growth as a pre-declared variant) of e_t r_{t+1} minus costs on |e_t - e_{t-1}|: 5 bp per side for the stock part, 10 bp for the fund part.
  - **Models.**
    - Linear-Sharpe: f = theta'x + b. Analytic gradient, L-BFGS via `scipy.optimize.minimize`, L2 penalty.
    - MLP-Sharpe: one tanh hidden layer of {5, 10, 20} units, hand-coded backprop in numpy. Dropout is replaced by L2.
    - Search: a pre-declared random search of 10 configurations on the last 10% of each training window. Refit every 252 sessions.
  - **LSTM-Sharpe** needs torch (section 7).
- **Feasible here:** Linear and MLP yes; LSTM no.

### 6.6 gayed_bilello_lrs_200dma (recommended as the baseline)

- **Sources.**
  - Gayed and Bilello (2016), via the [CXO summary](https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/)
  - [FinLab, 2017-2026](https://finlab.finance/en/blog/leveraged-etf-timing-backtest)
  - [QuantConnect SSO/SHY rule](https://www.quantconnect.com/research/15351/leveraged-etfs-with-systematic-risk-management/): Sharpe 0.555 vs 0.524 for SPY over five unstated years
- **Claimed.**
  - Gayed and Bilello, 1928-2015: 2x when above the 200-day SMA, Sharpe 0.51 vs 0.30; 1% leverage cost; switching costs ignored.
  - FinLab, next-close execution, 2017-01-04 to 2026-10-27 (CAGR / Sharpe / maximum drawdown / switches per year):
    - TQQQ with QQQ 200MA: 45.1% / 0.99 / -60.9% / 1.6
    - QLD: 33.4% / 1.01 / -44.8%
    - UPRO with SPY 200MA: 22.7% / 0.74 / -52.9%
    - SOXL with SOXX 200MA: 40.9% / 0.84 / -83.9%
    - None passed FinLab's robustness criteria.
- **Red flags.** In sample. Index underlyings. Switching costs ignored in the original.
- **Reimplementation.**
  - SMA200 of the stock's adj_close, which needs 200 sessions, so signals start in late 2022 under the 2022-01-03 data floor.
  - At close t: if adj_close_t > SMA200_t, hold the +2x fund at 25% (actual fund where it existed, synthetic otherwise and flagged); else cash.
  - Variants, pre-declared: the stock at 25% instead of the fund; next-close execution.
- **Feasible here:** yes. This is B3, which every ML model must beat.

### 6.7 chronos_bolt (recommended, conditional)

- **Source.**
  - [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) (Apache-2.0; PyPI `chronos-forecasting` 3.0.0 requires torch >= 2.7, < 3 and transformers >= 5)
  - Paper: [arXiv 2403.07815](https://arxiv.org/abs/2403.07815)
  - Chronos-Bolt comes in 9M, 21M, 48M and 205M parameters. Chronos-2 is 120M (and 28M). The repo says the models are trained on public datasets plus Gaussian-process synthetic series.
- **Claimed on stock returns (independent).**
  - [Rahimikia et al.](https://arxiv.org/abs/2511.18578), 512-day window: Chronos-large zero-shot R^2 -1.37%, directional accuracy "just above 51%", long-short 20.17%/yr gross.
  - [Kronos paper](https://arxiv.org/abs/2508.02739), XNAS: Chronos-L zero-shot RankIC 0.0030.
  - [Upadhyay](https://arxiv.org/abs/2611.12141): Chronos-Bolt and Chronos-2 beat no-change in none of the cells.
- **Red flags.** The training corpus must be checked for overlap with our names and dates before any read. Zero-shot R^2 is negative. torch is required.
- **Test (inference only; nothing to reimplement because the weights are the model).**
  - Input: for each name and date, the last 512 daily log prices.
  - Output: 5-step-ahead quantiles (0.1, 0.5, 0.9).
    - mu-hat_5 = median(log P_{t+5}) - log P_t
    - sigma-hat_5 = (q90 - q10)/2.563
  - Feed H.
  - Gate on DEV: pooled out-of-sample R^2 of mu-hat_5 > 0 and RankIC t >= 2. Otherwise stop, with no holdout read.
- **Feasible here:** only if the owner approves `torch-2.15.0+cpu` (209,528,982 bytes, from download.pytorch.org, which is not PyPI). Inference with Bolt-small on CPU is light.
  - A numpy T5 forward pass on safetensors weights is possible in principle, but it is error-prone without the reference implementation to check against. Not recommended.

### 6.8 hmm_gaussian_regime

- **Sources.**
  - [hmmlearn](https://github.com/hmmlearn/hmmlearn) (BSD-3-Clause; "limited-maintenance mode")
  - [QuantConnect hmmlearn example](https://www.quantconnect.com/docs/v2/writing-algorithms/machine-learning/popular-libraries/hmmlearn): 2-state GaussianHMM on SPY daily changes, 504-bar window, weekly retrain, no results
  - JM paper benchmark: [arXiv 2402.05272](https://arxiv.org/abs/2402.05272)
  - [hansen QQQ HMM](https://hansenvalueinvesting.github.io/qqq-hmm/): QQQ return, VIX change, distance from the 200-day SMA and DXY change; TQQQ/SQQQ with a 1-bar lag; result fields are placeholders; no code or license
- **Claimed.** JM paper, S&P 500 HMM: Sharpe 0.54 vs 0.48, maximum drawdown -28.9%, turnover 141%/yr.
- **Method in the JM paper.** 2-state Gaussian HMM on daily log returns. Rolling 3000-day window, refit daily, 10 initializations. States labelled by volatility. The online state is the last Viterbi state on the window, smoothed by requiring a k-day mean > 0.5 (k = 6 originally, then cross-validated).
- **Red flags.** High turnover. Smoothed probabilities (`smoothed_marginal_probabilities`) use future data: only filtered probabilities are allowed.
- **Reimplementation.**
  - statsmodels `MarkovRegression(r, k_regimes=2, trend='c', switching_variance=True).fit(search_reps=10)` on a rolling 504-session window, refit every 5 sessions.
  - Signal: high-volatility state if the 6-day mean of `filtered_marginal_probabilities` > 0.5. That state = cash; otherwise the stock (or the fund through H).
- **Feasible here:** yes. Use it as the comparator for `jump_model_sjm`.

### 6.9 moreira_muir_vol_managed

- **Sources.** [NBER w22208](https://econpapers.repec.org/RePEc:nbr:nberwo:22208); critique: [Cederburg et al.](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117)
- **Claimed.** Market alpha 4.9%/yr and Sharpe about 25% higher. Critique: 53 of 103 portfolios improve; real-time versions underperform.
- **Recipe.**
  - w_t = k / RV_21,t, where RV_21 is the previous 21 sessions' realized variance.
  - k is set from the expanding training window so that the average exposure is 0.25. The original uses the full sample, which is look-ahead.
  - Cap exposure at 0.5 (the fund) and floor it at 0. Rebalance monthly.
- **Feasible here:** yes. This is a benchmark for `har_garch_kelly_leverage`.

### 6.10 lund_rf_xgb_vol_leverage

- **Source.** [Andersson and Grahm (2025)](http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf). No code.
- **Method.**
  - Data 2012-01-02 to 2025-01-31, 3287 days, 80/20 time split, seed 42.
  - Features: RSI (14), momentum, MACD components, stochastic %K and %D, realized volatility and its lags 1-6, all z-scored with training statistics.
  - Target: |r_{t+1}|. Then sigma^2 = |r-hat|^2. mu = mean daily return over the 20 years before the test.
  - Rule: L = 2 if sigma^2 < 0.5714 mu, L = 1.5 if sigma^2 < 0.80 mu, else 1. Hyperparameters chosen by grid search.
- **Claimed.** See section 4: lost to static 2x.
- **Red flags.** One index, one short test, a biased variance proxy (factor 2/pi), a constant mu.
- **Recipe.** As published, but with `RandomForestRegressor` and `HistGradientBoostingRegressor` and the sigma^2 = (pi/2) x |r-hat|^2 fix, mapped onto our vehicles (stock 25% / half-half / fund 25%).
- **Feasible here:** yes. Low priority: it is dominated by `har_garch_kelly_leverage`, which targets variance directly.

### 6.11 qc_cnn_lstm_vol_target

- **Source.** [QuantConnect research 20371](https://www.quantconnect.com/research/20371/volatility-targeted-qqq-tlt-rotation-with-a-multi-scale-cnn-lstm-forecast/p1)
- **Method.**
  - Three parallel 1-D convolutions (kernels 3, 5 and 22; 32 channels each), then an LSTM with hidden size 64 and a dense head.
  - Input: a 22-day window of Parkinson volatility. Target: log mean Parkinson volatility over the next 22 bars.
  - Retrained monthly with a 70/30 split and early stopping (patience 6).
  - QQQ weight = clip(target vol / forecast, 0, 1); TLT gets the rest.
- **Claimed.** Sharpe 0.644 vs 0.591, about 2007 to the present, no costs.
- **Red flags.** No costs, one pair, a modest edge, and the target vol itself is grid-searched monthly by Calmar.
- **Recipe.** The torch version is not feasible here. An sklearn `MLPRegressor` on the same 22-lag log-Parkinson inputs is a stand-in, not faithful. Compare it to HAR, which uses the same information.
- **Feasible here:** no.

### 6.12 sma200_bt

- **Source.** [prismlfx/sma200-bt](https://github.com/prismlfx/sma200-bt) (MIT)
- **What it is.** A synthetic leveraged-ETF simulator: daily L x return - expense ratio - financing on the leveraged part (13-week T-bill + 40 bp).
- **Claimed.** Real TQQQ 2015-2024 grew 20.41x. The simulator gives 21.46x; a no-financing formula gives 33.00x. No strategy results.
- **Use for us.** A cross-check that our synthetic funds must carry an explicit cost: we use the measured 11.8%/yr. There is no T-bill series on disk, so its financing formula cannot be reproduced exactly.
- **Feasible here:** yes, as a formula. Not a model to test.

### 6.13 finrl_ensemble_drl

- **Sources.**
  - [AI4Finance FinRL](https://github.com/AI4Finance-Foundation/FinRL) (MIT)
  - Ensemble paper: [arXiv 2511.12120](https://arxiv.org/abs/2511.12120) (the ICAIF 2020 paper, posted 2025)
  - Environment: [env_stocktrading.py](https://raw.githubusercontent.com/AI4Finance-Foundation/FinRL/master/finrl/meta/env_stock_trading/env_stocktrading.py)
- **Claimed.**
  - Dow 30 constituents as of 01/01/2016; train 2009-01-01 to 2015-09-30; trade 2016-01-04 to 2020-05-08; 0.1% cost; retrained every 3 months.
  - Ensemble: Sharpe 1.30, return 13.0%/yr, volatility 9.7%, maximum drawdown -9.7%. PPO 1.10, A2C 1.12, DDPG 0.87, DJIA 0.47.
- **Red flags.**
  - Survivorship: 2016 constituents trained from 2009.
  - Trades fill at the close the agent observes (the same convention as ours, but optimistic).
  - The turbulence threshold is not stated.
  - Agent selection by validation Sharpe on 3-month windows.
  - RL sample efficiency on about 875 days is poor.
- **Recipe.** Not faithful without torch and stable-baselines3. CPU stand-in, not the published method: fitted Q-iteration with an sklearn `ExtraTreesRegressor` over discrete actions {cash, stock 25%, fund 25%}, with reward = next-session log growth net of costs and state = the `dmn_sharpe_lstm` features plus the HAR forecast.
- **Feasible here:** no (faithful).

### 6.14 zzr_drl_futures

- **Source.** Zhang, Zohren and Roberts, "Deep reinforcement learning for trading", [arXiv 1911.10107](https://arxiv.org/abs/1911.10107). DQN, policy gradient and A2C on 50 futures, 2011-2019.
- **Claimed.** The abstract says it beats classical time-series momentum "despite heavy transaction costs". No table was read.
- **Red flags.** Futures, volatility-scaled, no official code, no holdout.
- **Feasible here:** no. The same fitted-Q stand-in as 6.13 applies.

### 6.15 momentum_transformer_cpd

- **Source.** Wood, Giegerich, Roberts and Zohren, [arXiv 2112.08534](https://arxiv.org/abs/2112.08534); code in the same MIT repo as 6.5 (TensorFlow, plus a Gaussian-process changepoint module).
- **Claimed.**
  - 50 futures, average Sharpe 1995-2020: TFT 2.54, TFT-CPD 2.62, LSTM 1.70, TSMOM 1.03, long only 0.51.
  - 2015-2020: TFT 1.71, CPD 2.00, LSTM 0.82, TSMOM 0.24.
  - At 3 bp all deep models are negative (TFT -0.37, CPD -0.35, LSTM -1.05). Equity sleeve, 0 -> 3 bp: TFT 0.25 -> -0.10, LSTM 0.37 -> 0.06.
- **Red flags.** Edge erased by tiny costs; GPU-scale tuning.
- **Feasible here:** no.

### 6.16 qlib_alstm / 6.17 qlib_tra / 6.18 qlib_hist

- **Sources.**
  - [qlib benchmarks](https://github.com/microsoft/qlib/tree/main/examples/benchmarks) (MIT)
  - TRA: [README](https://github.com/microsoft/qlib/tree/main/examples/benchmarks/TRA), [arXiv 2106.12950](https://arxiv.org/abs/2106.12950)
  - HIST: [Wentao-Xu/HIST](https://github.com/Wentao-Xu/HIST) (no license shown), [arXiv 2110.13716](https://arxiv.org/abs/2110.13716)
- **Claimed (qlib table, CSI300).**
  - Alpha360: ALSTM IC 0.0497, AR 0.0626, IR 0.8651; TRA 0.0485 / 0.0920 / 1.2789; HIST IC 0.0522, AR 0.0987, IR 1.3726, MDD -0.0681; LightGBM AR 0.0558, IR 0.7632; GRU IR 0.9730; LSTM IR 0.8963; Transformer AR -0.0270.
  - Alpha158: TRA IC 0.0440, AR 0.0718, IR 1.0835; ALSTM IR 0.6992; Transformer IR 0.3970.
  - TRA README: ALSTM Sharpe 0.897 vs ALSTM+TRA 0.885; Transformer 1.028 vs +TRA 1.133. There is a known NaN-loss issue.
- **Red flags.** All cross-sectional and China-only. HIST needs a concept graph. All need torch.
- **Recipe if torch is approved.**
  - ALSTM: input 60 x 6 (Alpha360: 60 lags of open/high/low/close/vwap/volume, each divided by the latest close or volume). Recurrent layer, then attention-weighted sum of hidden states concatenated with the last state, then a linear head. MSE loss on the z-scored label; early stopping on validation. Use the hyperparameters from the qlib config file.
  - TRA adds K predictors and a router trained with Sinkhorn optimal transport.
  - HIST needs sector/peer groups in place of the Chinese concepts.
- **Feasible here:** no.

### 6.19 timesfm

- **Sources.**
  - [google-research/timesfm](https://github.com/google-research/timesfm) (Apache-2.0), [arXiv 2310.10688](https://arxiv.org/abs/2310.10688). TimesFM 2.5 has 200M parameters and 16k context; TimesFM 3.0 weights are non-commercial.
  - Finance fine-tune: [pfnet-research/timesfm_fin](https://github.com/pfnet-research/timesfm_fin), [arXiv 2412.09880](https://arxiv.org/abs/2412.09880), weights [pfnet/timesfm-1.0-200m-fin](https://huggingface.co/pfnet/timesfm-1.0-200m-fin) (CC BY-NC-SA 4.0)
- **Claimed.**
  - Rahimikia et al.: TimesFM-500M R^2 -2.80%, long-short -1.47%.
  - Kronos paper: XNAS RankIC 0.0112.
  - timesfm_fin self-reports Sharpe 1.68 vs 0.42 (original TimesFM) on the S&P 500 and 1.06 vs -1.75 on TOPIX500, after continual pretraining on 100M proprietary price points.
- **Red flags.** Negative zero-shot results; proprietary, possibly overlapping fine-tune data; non-commercial weights.
- **Feasible here:** no. PyPI `timesfm` 3.0.2 needs torch or flax; a jax-CPU route is untested.

### 6.20 moirai

- **Sources.** [SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts) (Apache-2.0 code), [arXiv 2402.02592](https://arxiv.org/abs/2402.02592); weights [moirai-2.0-R-small](https://huggingface.co/Salesforce/moirai-2.0-R-small): 11.4M parameters, cc-by-nc-4.0, "for research purposes only".
- **Claimed.** Kronos paper, XNAS zero-shot RankIC: Moirai-S -0.0008, Moirai-B 0.0013, Moirai-L 0.0007.
- **Feasible here:** no (torch; license).

### 6.21 lag_llama

- **Source.** [time-series-foundation-models/lag-llama](https://github.com/time-series-foundation-models/lag-llama) (Apache-2.0), [arXiv 2310.08278](https://arxiv.org/abs/2310.08278).
- **Claimed.** Probabilistic univariate forecasting. No stock-return trading evidence was found.
- **Feasible here:** no. It installs from GitHub only, and running GitHub code is not allowed.

### 6.22 kronos

- **Source.** [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) (MIT; AAAI 2026), [arXiv 2508.02739](https://arxiv.org/abs/2508.02739).
  - Models: mini 4.1M (2048 context), small 24.7M and base 102.3M (512 context); large 499.2M is not released.
- **Claimed.**
  - XNAS price-series RankIC (averaged over all tested frequencies): Kronos-S 0.0155, -B 0.0190, -L 0.0191. Zero-shot baselines: TimesFM 0.0112, Chronos-L 0.0030, Moirai-L 0.0007.
  - CSI300/800 top-k simulation with 0.15% cost: Kronos-large AER 0.2084, IR 1.6491; Chronos-large -0.0302 / -0.3384.
- **Red flags.**
  - "The pre-training data for Kronos extends up to June 2024" and covers 45 exchanges including XNAS, so any test of our names before July 2024 is contaminated. Only 2024-07 to 2025-06 of DEV, and the HOLDOUT, would be clean.
  - The best model is unreleased.
  - The code runs only from the repo.
- **Feasible here:** no.

### 6.23 meta_labeling_hudson_thames

- **Sources.**
  - [hudson-and-thames/meta-labeling](https://github.com/hudson-and-thames/meta-labeling) (no license shown)
  - [Wikipedia: Meta-Labeling](https://en.wikipedia.org/wiki/Meta-Labeling)
  - [toy example](https://hudsonthames.org/meta-labeling-a-toy-example/)
  - Critique: [QuantConnect forum](https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/)
- **What it does.** A secondary classifier estimates the probability that a primary rule's trade wins, and sizes or filters the trade.
- **Red flags.** Evidence is mostly synthetic. It helps only if the secondary model has information the primary does not. Overlapping labels need purging and an embargo.
- **Recipe for R1.**
  - Primary: R1 events (10%+ non-earnings drop, hold 5 sessions).
  - Label: 1 if the 5-session stock return exceeds the fund-vs-stock hurdle at that event's sigma-hat.
  - Model: logistic regression (or a shallow HGB classifier) on 2-3 features (sigma-hat, drop size, market drawdown), purged walk-forward with a 5-session embargo.
  - Output: hold the fund only if p-hat is above a pre-declared level.
  - The prior round had 299 trades in 86 episodes, so power is very low.
- **Feasible here:** yes, but low priority.

### 6.24 hobby_lstm_repos

- **Sources.**
  - [huseinzol05/Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models) (Apache-2.0, archived 2023): "accuracy 95.693%" with no defined metric, a 30-day test, no costs.
  - [jaungiers/LSTM-Neural-Network-for-Time-Series-Prediction](https://github.com/jaungiers/LSTM-Neural-Network-for-Time-Series-Prediction) (AGPL-3.0, about 5.2k stars): predicts normalized price windows with no trading test.
- **Red flags.** One-step price-level forecasts look accurate because of persistence. No costs, no holdout.
- **Feasible here:** no, and not worth it.

### 6.25 hobby_tqqq_ml_repos

- **Sources.**
  - [ktwu01/TQQQ-ML-trend](https://github.com/ktwu01/TQQQ-ML-trend) and its [blog post](https://koutian.is-a.dev/posts/2025/11/tqqq-ml-trend/): sklearn/torch/TF regressors; validation RMSE selection; no split dates, backtest, costs or results; README says MIT but the GitHub sidebar shows GPL-3.0.
  - [brayvid/trading-algorithm](https://github.com/brayvid/trading-algorithm): SPY MA crossover with ATR/RSI-adjusted thresholds, plus TQQQ 100/300-day crossover with a drawdown exit, 2011-01-01 to 2024-06-30. Aggressive setting CAGR 32%, MDD 58.2%; conservative 17.6%, 30.1%. Parameters chosen on the same period. No license.
- **Feasible here:** no faithful ML spec exists. The brayvid rules are trivial but tuned in sample. Not recommended.

---

## 7. Feasibility on this machine

- **Hardware and libraries.**
  - 4 cores, 15 GB RAM, 7.1 GB free disk, no GPU.
  - Python 3.13 with sklearn 1.10.0, statsmodels 0.15.0, arch 9.0.0, scipy 1.18.1, pandas 3.1.2, numpy 2.5.5. MarkovRegression, HARX/GARCH, HistGradientBoosting and MLPRegressor import fine.
  - Not installed: torch, lightgbm, xgboost, catboost, hmmlearn, jumpmodels, chronos, timesfm.
- **torch.**
  - The PyPI Linux wheel (torch 2.15.0) is 539 MB, plus CUDA dependencies: nvidia-cudnn-cu13 519 MB, cusparselt 170 MB, nccl 216 MB, nvshmem 135 MB, and triton. That is about 1.75 GB to download and an estimated 3-4 GB installed, over the 2 GB budget.
  - The CPU-only wheel `torch-2.15.0+cpu-cp313-cp313-manylinux_2_28_x86_64.whl` is 209,528,982 bytes on download.pytorch.org. That index is not PyPI, so the owner must approve it.
  - Every torch model is blocked until then: DMN-LSTM, ALSTM, TRA, HIST, Chronos, Kronos, Moirai and the CNN-LSTM.
- **lightgbm and xgboost.**
  - lightgbm 4.7.0 is a 3,476,028-byte PyPI wheel (needs narwhals, numpy, scipy). It fits the budget.
  - xgboost 3.4.1 is a 57,615,456-byte wheel, and on Linux it requires nvidia-nccl-cu13, so prefer lightgbm.
  - sklearn's HistGradientBoosting is a close stand-in (no L1 penalty, no row bagging).
- **Pure-numpy reimplementations are feasible** for the Statistical Jump Model, Linear/MLP Sharpe nets and fitted-Q; statsmodels covers HMM and Markov switching.
- **Data** (`results/survey_counts.json`):
  - SPY rows run 2021-10-01 to 2026-12-14.
  - DEV = 875 sessions, i.e. 41 non-overlapping 21-session blocks or 175 5-session blocks.
  - HOLDOUT = 356 sessions, i.e. 16 blocks of 21 or 71 blocks of 5.
  - The fund list has 339 single-stock +2x/-2x funds (283 long, 56 inverse) on 199 underlyings. 121 of those underlyings have full DEV coverage in the panel.
  - Only 26 funds (21 long, 5 inverse) on 10 underlyings have at least 250 DEV sessions of actual closes. In HOLDOUT, 162 funds on 95 underlyings do.
  - So DEV fund-level results are mostly synthetic (flagged), while HOLDOUT is mostly actual funds.
  - Published windows (3000 days for the Jump Model and HMM, 8-year validation, 20-year means) are impossible. Every model must be pooled across names or use shorter windows, and that is a declared deviation from the original.
- **Network.** huggingface.co and pypi.org are reachable. quantstart.com is blocked (that host would have to be allowed in the session's network settings). One SSRN abstract returned 403.

---

## 8. Recommended tests and protocol

**Finalists to pre-declare** (ids; primary spec in section 6; one primary spec each):

1. `jump_model_sjm`: pooled centroids, lambda by trailing 504-session validation, bull = stock 25%, bear = cash; HMM as comparator.
2. `qlib_lgb_alpha158`: faithful cross-sectional IC test, plus the 5-session absolute-return variant feeding H.
3. `har_garch_kelly_leverage`: HAR (primary) and GARCH(1,1)-t sigma^2-hat, constant shrunk mu-hat, half Kelly, vehicle rule.
4. `pinelis_ruppert_rf_merton`: pooled RF mu-hat and sigma-hat over 21 sessions, gamma = 4, monthly.
5. `dmn_sharpe_lstm`: Linear-Sharpe (primary) and MLP-Sharpe, long-only, costs in the loss.
6. `gayed_bilello_lrs_200dma`: baseline B3. It is also tested against B1 itself.
7. `chronos_bolt`: zero-shot, only after owner approval of the CPU wheel; kill on DEV if R^2 <= 0.

**Order of work.**

1. Build H and the benchmarks B0-B3 and `moreira_muir_vol_managed`. Check actual-vs-synthetic fund returns on the 26 DEV funds.
2. Score forecasts on DEV walk-forward:
   - sigma^2: QLIKE against EWMA
   - mu: R^2 against zero and against the trailing mean, with block-bootstrap intervals
   - A mu model with R^2 <= 0 does not proceed.
3. Run the decision rules on DEV, comparing log growth per $10,000 against B1 and B3. Record all results, failures included.
4. Write PREREG: finalists, exact specs, the family size m, Holm, and the label rules. Then read HOLDOUT once.

**Labels.**
- "Tested" requires at least 12 independent episodes and |t| >= 2 after Holm on out-of-sample data. Otherwise at most "promising", or "failed".
- Power check (`results/survey_power_notes.json`, two-sided alpha = 0.05):
  - HOLDOUT, 16 blocks of 21 sessions: the first Holm step needs |t| >= 2.13 with m = 1, 3.11 with m = 7 and 3.73 with m = 25. In other words, mean/SD per block of at least 0.53, 0.78 and 0.93.
  - DEV, 41 blocks: |t| >= 2.84 at m = 7.
  - Event signals with 5-session episodes (71 holdout blocks): |t| >= 2.77 at m = 7.
- With 16 holdout blocks, only large effects can be confirmed. Section 3.2 suggests realistic effects are small, so "promising" or "failed" are the likely outcomes.
- A backtest never becomes a live rule by itself.

**Kill rules, declared now.**
- Any mu model whose DEV out-of-sample R^2 is <= 0 stops.
- Any model whose DEV log growth does not beat both B1 and B3 does not go to HOLDOUT.
- Inverse-fund arms are reported but never selected.
- Kronos and other models whose pretraining overlaps the test dates are excluded.

---

## 9. Sources

GitHub repositories:
- https://github.com/microsoft/qlib/tree/main/examples/benchmarks
- https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
- https://raw.githubusercontent.com/microsoft/qlib/main/qlib/contrib/data/loader.py
- https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/handler.py
- https://github.com/microsoft/qlib/tree/main/examples/benchmarks/TRA
- https://github.com/Wentao-Xu/HIST
- https://github.com/Yizhan-Oliver-Shu/jump-models
- https://raw.githubusercontent.com/Yizhan-Oliver-Shu/jump-models/master/jumpmodels/jump.py
- https://github.com/kieranjwood/trading-momentum-transformer
- https://raw.githubusercontent.com/kieranjwood/trading-momentum-transformer/master/mom_trans/deep_momentum_network.py
- https://raw.githubusercontent.com/kieranjwood/trading-momentum-transformer/master/settings/hp_grid.py
- https://github.com/hmmlearn/hmmlearn
- https://github.com/bashtage/arch
- https://github.com/AI4Finance-Foundation/FinRL
- https://raw.githubusercontent.com/AI4Finance-Foundation/FinRL/master/finrl/meta/env_stock_trading/env_stocktrading.py
- https://github.com/amazon-science/chronos-forecasting
- https://github.com/google-research/timesfm
- https://github.com/pfnet-research/timesfm_fin
- https://github.com/SalesforceAIResearch/uni2ts
- https://github.com/time-series-foundation-models/lag-llama
- https://github.com/shiyu-coder/Kronos
- https://github.com/hudson-and-thames/meta-labeling
- https://github.com/huseinzol05/Stock-Prediction-Models
- https://github.com/jaungiers/LSTM-Neural-Network-for-Time-Series-Prediction
- https://github.com/ktwu01/TQQQ-ML-trend
- https://github.com/brayvid/trading-algorithm
- https://github.com/prismlfx/sma200-bt

Papers and articles:
- Jump model: https://arxiv.org/abs/2402.05272 ; https://ideas.repec.org/a/pal/assmgt/v25y2024i5d10.1057_s41260-024-00376-x.html
- Deep Momentum Networks: https://arxiv.org/abs/1904.04912 ; Momentum Transformer: https://arxiv.org/abs/2112.08534
- TRA: https://arxiv.org/abs/2106.12950 ; HIST: https://arxiv.org/abs/2110.13716
- Pinelis and Ruppert: https://arxiv.org/abs/2003.00656
- Lund thesis: http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf
- HAR: https://doi.org/10.1093/jjfinec/nbp001 ; arch HARX docs: https://arch.readthedocs.io/en/latest/univariate/mean.html
- Moreira and Muir: https://econpapers.repec.org/RePEc:nbr:nberwo:22208 ; Cederburg et al.: https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117
- Volatility targeting (Harvey et al. summary): https://alphaarchitect.com/2019/05/22/volatility-targeting-improves-risk-adjusted-returns/
- Gayed and Bilello summary: https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/
- FinLab: https://finlab.finance/en/blog/leveraged-etf-timing-backtest
- QuantConnect: https://www.quantconnect.com/research/20371/volatility-targeted-qqq-tlt-rotation-with-a-multi-scale-cnn-lstm-forecast/p1 ; https://www.quantconnect.com/research/15351/leveraged-etfs-with-systematic-risk-management/ ; https://www.quantconnect.com/docs/v2/writing-algorithms/machine-learning/popular-libraries/hmmlearn ; https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/
- hansen QQQ HMM: https://hansenvalueinvesting.github.io/qqq-hmm/ ; ktwu01 blog: https://koutian.is-a.dev/posts/2025/11/tqqq-ml-trend/
- FinRL ensemble: https://arxiv.org/abs/2511.12120 ; Zhang, Zohren and Roberts: https://arxiv.org/abs/1911.10107
- Chronos: https://arxiv.org/abs/2403.07815 ; https://pypi.org/project/chronos-forecasting/ ; TimesFM: https://arxiv.org/abs/2310.10688 ; timesfm_fin: https://arxiv.org/abs/2412.09880 ; https://huggingface.co/pfnet/timesfm-1.0-200m-fin
- Moirai: https://arxiv.org/abs/2402.02592 ; https://huggingface.co/Salesforce/moirai-2.0-R-small ; Lag-Llama: https://arxiv.org/abs/2310.08278 ; Kronos: https://arxiv.org/abs/2508.02739
- Rahimikia, Ni and Wang: https://arxiv.org/abs/2511.18578 ; Upadhyay: https://arxiv.org/abs/2611.12141 ; Noguer i Alonso and Franklin: https://arxiv.org/abs/2606.27100
- Fischer and Krauss: https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669 ; Krauss, Do and Huck: https://econpapers.repec.org/RePEc:eee:ejores:v:259:y:2017:i:2:p:689-702
- Avramov, Cheng and Metzker: https://econpapers.repec.org/RePEc:inm:ormnsc:v:69:y:2023:i:5:p:2587-2619 ; Goyal, Welch and Zafirov: https://ideas.repec.org/a/oup/rfinst/v37y2024i11p3490-3557..html
- Nagel: https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf ; M6: https://arxiv.org/abs/2310.13357v1
- Leveraged-ETF facts: https://arxiv.org/abs/2604.27287 ; https://arxiv.org/abs/2504.20116 ; https://arxiv.org/abs/2506.19200 ; https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7325618 (403; unverified)
- Meta-labeling: https://en.wikipedia.org/wiki/Meta-Labeling ; https://hudsonthames.org/meta-labeling-a-toy-example/
- Packages: https://pypi.org/project/torch/ ; https://download.pytorch.org/whl/cpu ; https://pypi.org/project/jumpmodels/
