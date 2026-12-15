# Levered-fund round: sources

Every repository, paper and method this round used or reviewed, with links. 2026-12-15. Nothing downloaded from
GitHub or the web was executed: each method was read and rebuilt in `code/`. Full notes and claimed results per
candidate: `docs/survey_ml.md` (ML) and `docs/survey_math.md` (theorems, with a complete reference list).

## 1. GitHub repositories and ML papers (25 candidates; status in this round)

| Candidate | Repository / page | Paper | What we did |
|---|---|---|---|
| Statistical jump model | https://github.com/Yizhan-Oliver-Shu/jump-models (Apache-2.0); https://pypi.org/project/jumpmodels/ | Shu, Yu and Mulvey 2024, https://arxiv.org/abs/2402.05272 ; https://ideas.repec.org/a/pal/assmgt/v25y2024i5d10.1057_s41260-024-00376-x.html | Rebuilt: M05 (Kelly) and M06 (0/1). Killed. |
| qlib LightGBM on Alpha158 | https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM ; features: https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py (MIT) | qlib benchmark README | Rebuilt with sklearn HistGradientBoosting: M01, and M09's features. Killed. |
| HAR / GARCH volatility and Kelly sizing | https://github.com/bashtage/arch (NCSA) | Corsi 2009, https://doi.org/10.1093/jjfinec/nbp001 ; Bollerslev 1986, https://doi.org/10.1016/0304-4076(86)90063-1 | HAR variance in T02, T03; EWMA in T01; GBDT variance in M07. |
| Random forests into Merton | no code released | Pinelis and Ruppert 2022, https://arxiv.org/abs/2003.00656 | Rebuilt: M03; the only ML finalist (with X7). |
| Deep Momentum Networks (Sharpe loss) | https://github.com/kieranjwood/trading-momentum-transformer (MIT) | Lim, Zohren and Roberts 2019, https://arxiv.org/abs/1904.04912 | MLP stand-in for the LSTM: M02. Killed. |
| 200-day SMA leverage rule | https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/ ; https://finlab.finance/en/blog/leveraged-etf-timing-backtest | Gayed and Bilello 2016, https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701 | T05, T06, T07 (benchmark B3). Failed. |
| Chronos / Chronos-Bolt | https://github.com/amazon-science/chronos-forecasting (Apache-2.0) | https://arxiv.org/abs/2403.07815 ; evidence https://arxiv.org/abs/2511.18578 | Not run (needs torch). |
| 2-state HMM / Markov switching | https://github.com/hmmlearn/hmmlearn ; https://www.statsmodels.org/stable/generated/statsmodels.tsa.regime_switching.markov_regression.MarkovRegression.html | Hamilton 1989, https://doi.org/10.2307/1912559 | Rebuilt with statsmodels: M04. Killed. |
| Volatility-managed portfolios | — | Moreira and Muir 2017, https://doi.org/10.1111/jofi.12513 (NBER https://econpapers.repec.org/RePEc:nbr:nberwo:22208); critique Cederburg et al. 2020, https://doi.org/10.1016/j.jfineco.2020.04.015 | T04. Failed. |
| RF / XGBoost volatility to leverage | http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf | Andersson and Grahm 2025 (thesis) | Not rebuilt (dominated by HAR); its result was negative. |
| CNN-LSTM volatility targeting | https://www.quantconnect.com/research/20371/volatility-targeted-qqq-tlt-rotation-with-a-multi-scale-cnn-lstm-forecast/p1 | — | Not run (torch). |
| sma200-bt simulator | https://github.com/prismlfx/sma200-bt (MIT) | — | Cost cross-check idea only. |
| FinRL ensemble deep RL | https://github.com/AI4Finance-Foundation/FinRL (MIT) | https://arxiv.org/abs/2511.12120 | Stand-in: fitted Q-iteration (Ernst, Geurts and Wehenkel 2005, https://www.jmlr.org/papers/v6/ernst05a.html), M08. Killed. |
| Deep RL for futures | — | Zhang, Zohren and Roberts 2019, https://arxiv.org/abs/1911.10107 | Covered by the M08 stand-in. |
| Momentum Transformer | https://github.com/kieranjwood/trading-momentum-transformer | https://arxiv.org/abs/2112.08534 | Not run (TensorFlow). |
| qlib ALSTM | https://github.com/microsoft/qlib/tree/main/examples/benchmarks | — | Not run (torch). |
| qlib TRA | https://github.com/microsoft/qlib/tree/main/examples/benchmarks/TRA | https://arxiv.org/abs/2106.12950 | Not run (torch). |
| HIST | https://github.com/Wentao-Xu/HIST | https://arxiv.org/abs/2110.13716 | Not run (torch, concept graph). |
| TimesFM / timesfm_fin | https://github.com/google-research/timesfm ; https://github.com/pfnet-research/timesfm_fin | https://arxiv.org/abs/2310.10688 ; https://arxiv.org/abs/2412.09880 | Not run (torch). |
| Moirai | https://github.com/SalesforceAIResearch/uni2ts | https://arxiv.org/abs/2402.02592 ; https://arxiv.org/abs/2606.27100 | Not run (torch; non-commercial weights). |
| Lag-Llama | https://github.com/time-series-foundation-models/lag-llama | https://arxiv.org/abs/2310.08278 | Not run (GitHub-only install). |
| Kronos | https://github.com/shiyu-coder/Kronos | https://arxiv.org/abs/2508.02739 | Not run (repository code, torch; pretraining overlaps DEV). |
| Meta-labeling | https://github.com/hudson-and-thames/meta-labeling ; https://hudsonthames.org/meta-labeling-a-toy-example/ ; critique https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/ | — | Not run (too few R1 episodes). |
| Hobby LSTM repos | https://github.com/huseinzol05/Stock-Prediction-Models ; https://github.com/jaungiers/LSTM-Neural-Network-for-Time-Series-Prediction | — | Not rebuilt (no usable spec). |
| Hobby TQQQ repos | https://github.com/ktwu01/TQQQ-ML-trend ; https://github.com/brayvid/trading-algorithm | — | Not rebuilt (in-sample only). |

Context papers on ML in finance and on leveraged ETFs (survey_ml.md section 4): Fischer and Krauss 2018,
https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669 ; Krauss, Do and Huck 2017,
https://econpapers.repec.org/RePEc:eee:ejores:v:259:y:2017:i:2:p:689-702 ; Avramov, Cheng and Metzker 2023,
https://econpapers.repec.org/RePEc:inm:ormnsc:v:69:y:2023:i:5:p:2587-2619 ; Goyal, Welch and Zafirov 2024,
https://ideas.repec.org/a/oup/rfinst/v37y2024i11p3490-3557..html ; Nagel 2025,
https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf ; M6 competition,
https://arxiv.org/abs/2310.13357v1 ; Bianchi and Goldberg 2026, https://arxiv.org/abs/2604.27287 ; Hsieh et al. 2025,
https://arxiv.org/abs/2504.20116 ; Forsyth, van Staden and Li 2025, https://arxiv.org/abs/2506.19200 ; Goyle and
Revtsov, https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7325618 (returned 403; snippets only, unverified).

## 2. Theorems and methods that generate the strategies

| Theorem / method | Link | Used in |
|---|---|---|
| Kelly criterion | https://doi.org/10.1002/j.1538-7305.1956.tb03809.x | T01-T03, T10, sizing |
| Merton portfolio choice (1969, 1971) | https://doi.org/10.2307/1926560 ; https://doi.org/10.1016/0022-0531(71)90038-X | T01-T04, M03 |
| Thorp, fractional Kelly under estimation error | https://doi.org/10.1016/S1872-0978(06)01009-X | T03, half-Kelly shrink |
| Samuelson 1979 (Kelly critique) | https://econpapers.repec.org/RePEc:eee:jbfina:v:3:y:1979:i:4:p:305-307 | survey T09 |
| Daily-reset fund identity (Avellaneda and Zhang 2010) | https://doi.org/10.1137/090760805 | vehicle rule, synthetic funds, drag decomposition |
| Ito's lemma | https://en.wikipedia.org/wiki/It%C3%B4%27s_lemma | variance drag |
| Cheng and Madhavan 2009 (LETF dynamics) | https://joim.com/dynamics-leveraged-inverse-exchange-traded-funds | survey T04, T13 |
| Chacko and Viceira 2005 | https://doi.org/10.1093/rfs/hhi035 | T04 framing |
| Fernholz and Shay 1982 (volatility pumping) | https://www.econbiz.de/Record/stochastic-portfolio-theory-and-stock-market-equilibrium-fernholz-robert/10005302524 | T08, T09 |
| Cover 1991 (universal portfolios) | https://doi.org/10.1111/j.1467-9965.1991.tb00002.x | T09 |
| GJR-GARCH | https://doi.org/10.1111/j.1540-6261.1993.tb05128.x | survey Monte Carlo |
| RiskMetrics EWMA | https://www.msci.com/research-and-insights/paper/1996-riskmetrics-technical-document | T01, X2 levels |
| Parkinson range variance | https://doi.org/10.1086/296071 ; https://econpapers.repec.org/RePEc:ucp:jnlbus:v:53:y:1980:i:1:p:61-65 | HAR inputs, M03 features |
| Patton 2011 (QLIKE) | https://doi.org/10.1016/j.jeconom.2010.03.034 | M07 scoring |
| Optional stopping theorem | https://en.wikipedia.org/wiki/Optional_stopping_theorem | exit framing, regression |
| Wald's equation | https://en.wikipedia.org/wiki/Wald%27s_equation | exit framing |
| Reflection principle | https://en.wikipedia.org/wiki/Reflection_principle_(Wiener_process) | first-passage predictions |
| Broadie, Glasserman and Kou 1997 (discrete monitoring) | https://doi.org/10.1111/1467-9965.00035 | K2/K3 barrier shift |
| Kaminski and Lo 2014 (stop-loss rules) | https://doi.org/10.1016/j.finmar.2013.07.001 | exit framing |
| Bertram 2010 (OU optimal levels) | https://doi.org/10.1016/j.physa.2010.01.045 | X5 framing |
| Leung and Li 2015 (OU optimal stopping) | https://doi.org/10.1142/S021902491550020X | X5 framing |
| Average true range (Wilder) | https://en.wikipedia.org/wiki/Average_true_range | X3, X4, X5 levels |
| Lo and MacKinlay 1988 (variance ratio) | https://doi.org/10.1093/rfs/1.1.41 | long both funds (survey T12) |
| Gerhold et al. 2014 (no-trade band) | https://doi.org/10.1007/s00780-013-0210-y ; https://arxiv.org/abs/1108.1167 | rebalancing band |
| Bessembinder 2018 (skewness) | https://doi.org/10.1016/j.jfineco.2018.06.004 | judging B&H by the median |
| Frazzini and Pedersen (embedded leverage) | https://www.nber.org/papers/w18558 | fund carry |
| Grossman and Stiglitz 1980 | https://www.jstor.org/stable/1805228 | admissibility of edges |
| Kyle 1985; Toth et al. 2011; Abdi and Ranaldo 2017 | https://doi.org/10.2307/1913210 ; https://doi.org/10.1103/PhysRevX.1.021006 ; https://doi.org/10.1093/rfs/hhx084 | impact and spread checks |
| Put-call parity, BSM, Merton 1973 | https://doi.org/10.1111/j.1540-6261.1969.tb01694.x ; https://doi.org/10.1086/260062 ; https://doi.org/10.2307/3003143 | option rules (not run) |
| Variance risk premium | https://doi.org/10.1093/rfs/hhn038 ; https://doi.org/10.2469/faj.v71.n6.1 ; https://doi.org/10.1016/j.jfineco.2009.01.001 ; https://doi.org/10.1111/j.1540-6261.2009.01462.x | option rules (not run) |
| FTAP and Breeden-Litzenberger | https://doi.org/10.1016/0022-0531(79)90043-7 ; https://doi.org/10.1016/0304-4149(81)90026-0 ; https://doi.org/10.1007/BF01450498 ; https://www.jstor.org/stable/2352653 | option rules (not run) |
| Leveraged-ETF rebalancing flows | https://ideas.repec.org/a/oup/revfin/v20y2016i6p2379-2409..html ; https://doi.org/10.1016/j.finmar.2018.09.001 | survey T13 (not run) |

## 3. Statistics and testing

| Method | Link |
|---|---|
| Holm 1979 | https://www.jstor.org/stable/4615733 |
| Benjamini and Hochberg 1995 | https://doi.org/10.1111/j.2517-6161.1995.tb02031.x |
| Harvey, Liu and Zhu 2016 (t >= 3) | https://doi.org/10.1093/rfs/hhv059 |
| Deflated Sharpe ratio (Bailey and Lopez de Prado 2014) | https://doi.org/10.3905/jpm.2014.40.5.094 |
| Probability of backtest overfitting (CSCV) | https://ssrn.com/abstract=2326253 |
| Lo 2002, Sharpe ratio standard error | https://doi.org/10.2469/faj.v58.n4.2453 |
| Newey and West 1987 | https://doi.org/10.2307/1913610 |
| Cox and Miller 1965, The Theory of Stochastic Processes (two-barrier series) | book, no link |

## 4. Data (read-only, on disk)

Yahoo Finance daily bars via yfinance (panel files under `scratchpad/ant/data/`), the fund list
`scratchpad/ant/panel/letf_pairs.csv` (issuer pages and SEC filings cited per row), Nasdaq earnings dates, and VIX
closes from the project's `research/edge/scoreedge.py` (Cboe official closes with a FRED fallback). Equity premium
reference: Damodaran, https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histret.html .

## 5. Appendix: every link cited in this round's documents and code

Extracted by `grep` from docs/survey_ml.md, docs/survey_math.md, docs/PREREG.md, code/*.py and the R1 exits build
report. Links containing parentheses appear in full in the tables above.

- http://lup.lub.lu.se/student-papers/record/9212648/
- http://lup.lub.lu.se/student-papers/record/9212648/file/9212658.pdf
- https://alphaarchitect.com/2019/05/22/volatility-targeting-improves-risk-adjusted-returns/
- https://arch.readthedocs.io/en/latest/univariate/mean.html
- https://arxiv.org/abs/1108.1167
- https://arxiv.org/abs/1904.04912
- https://arxiv.org/abs/1911.10107
- https://arxiv.org/abs/2003.00656
- https://arxiv.org/abs/2106.12950
- https://arxiv.org/abs/2110.13716
- https://arxiv.org/abs/2112.08534
- https://arxiv.org/abs/2310.08278
- https://arxiv.org/abs/2310.10688
- https://arxiv.org/abs/2310.13357v1
- https://arxiv.org/abs/2402.02592
- https://arxiv.org/abs/2402.05272
- https://arxiv.org/abs/2403.07815
- https://arxiv.org/abs/2412.09880
- https://arxiv.org/abs/2504.20116
- https://arxiv.org/abs/2506.19200
- https://arxiv.org/abs/2508.02739
- https://arxiv.org/abs/2511.12120
- https://arxiv.org/abs/2511.18578
- https://arxiv.org/abs/2604.27287
- https://arxiv.org/abs/2606.27100
- https://arxiv.org/abs/2611.12141
- https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf
- https://doi.org/10.1002/j.1538-7305.1956.tb03809.x
- https://doi.org/10.1007/BF01450498
- https://doi.org/10.1007/s00780-013-0210-y
- https://doi.org/10.1016/j.finmar.2013.07.001
- https://doi.org/10.1016/j.finmar.2018.09.001
- https://doi.org/10.1016/j.jeconom.2010.03.034
- https://doi.org/10.1016/j.jfineco.2009.01.001
- https://doi.org/10.1016/j.jfineco.2018.06.004
- https://doi.org/10.1016/j.jfineco.2020.04.015
- https://doi.org/10.1016/j.physa.2010.01.045
- https://doi.org/10.1086/260062
- https://doi.org/10.1086/296071
- https://doi.org/10.1093/jjfinec/nbp001
- https://doi.org/10.1093/rfs/1.1.41
- https://doi.org/10.1093/rfs/hhi035
- https://doi.org/10.1093/rfs/hhn038
- https://doi.org/10.1093/rfs/hhv059
- https://doi.org/10.1093/rfs/hhx084
- https://doi.org/10.1103/PhysRevX.1.021006
- https://doi.org/10.1111/1467-9965.00035
- https://doi.org/10.1111/j.1467-9965.1991.tb00002.x
- https://doi.org/10.1111/j.1540-6261.1969.tb01694.x
- https://doi.org/10.1111/j.1540-6261.1993.tb05128.x
- https://doi.org/10.1111/j.1540-6261.2006.00836.x
- https://doi.org/10.1111/j.1540-6261.2009.01462.x
- https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- https://doi.org/10.1111/jofi.12513
- https://doi.org/10.1137/090760805
- https://doi.org/10.1142/S021902491550020X
- https://doi.org/10.2307/1912559
- https://doi.org/10.2307/1913210
- https://doi.org/10.2307/1913610
- https://doi.org/10.2307/1926560
- https://doi.org/10.2307/3003143
- https://doi.org/10.2469/faj.v58.n4.2453
- https://doi.org/10.2469/faj.v71.n6.1
- https://doi.org/10.3905/jpm.2014.40.5.094
- https://download.pytorch.org/whl/cpu
- https://econpapers.repec.org/RePEc:eee:ejores:v:259:y:2017:i:2:p:689-702
- https://econpapers.repec.org/RePEc:eee:ejores:v:270:y:2018:i:2:p:654-669
- https://econpapers.repec.org/RePEc:eee:jbfina:v:3:y:1979:i:4:p:305-307
- https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117
- https://econpapers.repec.org/RePEc:inm:ormnsc:v:69:y:2023:i:5:p:2587-2619
- https://econpapers.repec.org/RePEc:nbr:nberwo:22208
- https://econpapers.repec.org/RePEc:ucp:jnlbus:v:53:y:1980:i:1:p:61-65
- https://en.wikipedia.org/wiki/Average_true_range
- https://en.wikipedia.org/wiki/It%C3%B4%27s_lemma
- https://en.wikipedia.org/wiki/Meta-Labeling
- https://en.wikipedia.org/wiki/Optional_stopping_theorem
- https://en.wikipedia.org/wiki/Wald%27s_equation
- https://finlab.finance/en/blog/leveraged-etf-timing-backtest
- https://github.com/AI4Finance-Foundation/FinRL
- https://github.com/SalesforceAIResearch/uni2ts
- https://github.com/Wentao-Xu/HIST
- https://github.com/Yizhan-Oliver-Shu/jump-models
- https://github.com/amazon-science/chronos-forecasting
- https://github.com/bashtage/arch
- https://github.com/brayvid/trading-algorithm
- https://github.com/google-research/timesfm
- https://github.com/hmmlearn/hmmlearn
- https://github.com/hudson-and-thames/meta-labeling
- https://github.com/huseinzol05/Stock-Prediction-Models
- https://github.com/jaungiers/LSTM-Neural-Network-for-Time-Series-Prediction
- https://github.com/kieranjwood/trading-momentum-transformer
- https://github.com/ktwu01/TQQQ-ML-trend
- https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/handler.py
- https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py
- https://github.com/microsoft/qlib/tree/main/examples/benchmarks
- https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM
- https://github.com/microsoft/qlib/tree/main/examples/benchmarks/TRA
- https://github.com/pfnet-research/timesfm_fin
- https://github.com/prismlfx/sma200-bt
- https://github.com/shiyu-coder/Kronos
- https://github.com/time-series-foundation-models/lag-llama
- https://hansenvalueinvesting.github.io/qqq-hmm/
- https://hudsonthames.org/meta-labeling-a-toy-example/
- https://huggingface.co/Salesforce/moirai-2.0-R-small
- https://huggingface.co/pfnet/timesfm-1.0-200m-fin
- https://ideas.repec.org/a/oup/revfin/v20y2016i6p2379-2409..html
- https://ideas.repec.org/a/oup/rfinst/v37y2024i11p3490-3557..html
- https://ideas.repec.org/a/pal/assmgt/v25y2024i5d10.1057_s41260-024-00376-x.html
- https://joim.com/dynamics-leveraged-inverse-exchange-traded-funds
- https://koutian.is-a.dev/posts/2025/11/tqqq-ml-trend/
- https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histret.html
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7325618
- https://pypi.org/project/chronos-forecasting/
- https://pypi.org/project/jumpmodels/
- https://pypi.org/project/torch/
- https://raw.githubusercontent.com/AI4Finance-Foundation/FinRL/master/finrl/meta/env_stock_trading/env_stocktrading.py
- https://raw.githubusercontent.com/Yizhan-Oliver-Shu/jump-models/master/jumpmodels/jump.py
- https://raw.githubusercontent.com/kieranjwood/trading-momentum-transformer/master/mom_trans/deep_momentum_network.py
- https://raw.githubusercontent.com/kieranjwood/trading-momentum-transformer/master/settings/hp_grid.py
- https://raw.githubusercontent.com/microsoft/qlib/main/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
- https://raw.githubusercontent.com/microsoft/qlib/main/qlib/contrib/data/loader.py
- https://ssrn.com/abstract=2326253
- https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/
- https://www.econbiz.de/Record/stochastic-portfolio-theory-and-stock-market-equilibrium-fernholz-robert/10005302524
- https://www.jmlr.org/papers/v6/ernst05a.html
- https://www.jstor.org/stable/1805228
- https://www.jstor.org/stable/2352653
- https://www.jstor.org/stable/4615733
- https://www.msci.com/research-and-insights/paper/1996-riskmetrics-technical-document
- https://www.nber.org/papers/w18558
- https://www.quantconnect.com/docs/v2/writing-algorithms/machine-learning/popular-libraries/hmmlearn
- https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/
- https://www.quantconnect.com/research/15351/leveraged-etfs-with-systematic-risk-management/
- https://www.quantconnect.com/research/20371/volatility-targeted-qqq-tlt-rotation-with-a-multi-scale-cnn-lstm-forecast/p1
- https://www.statsmodels.org/stable/generated/statsmodels.tsa.regime_switching.markov_regression.MarkovRegression.html
