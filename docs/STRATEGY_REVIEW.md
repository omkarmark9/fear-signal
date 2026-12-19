# Model training and optimization strategy: a brief for an independent reviewer

Written 2026-12-19 by the research agent that has run this repo since 2026-11-24.

**Purpose.** This brief lets a reviewer judge three things:
- whether the research strategy is sound;
- why 25 days of work produced no tradable rule;
- whether the proposed change fixes that.

Every number cites a file in this repo, or was computed by the script in Appendix A. The full list of tests is in
`research/fy/docs/LEARNED.md`.

---

## 0. Summary

- **Objective.** Maximize the long-run log growth of the owner's principal. The policy chooses:
  - F: whether to add exposure;
  - the vehicle and its leverage;
  - the position size;
  - y: whether to sell at +x% after buying.

  Vehicles are plain and leveraged ETFs only; the owner dropped options on 2026-12-17. This is research only, and
  no orders are placed.
- **Result.** No rule has earned the right to size a trade.
  - About 1,000 counted trials and 135 tested rows.
  - No entry signal survived its one-time holdout read.
  - 0 of 23 exit rules beat their controls.
  - The best candidate is "promising" at t 0.91: a random-forest exposure rule on 2x funds.
- **Cost.**
  - 274 commits, 108 of which are fixes, review rounds, locks or amendments.
  - 97 multi-agent workflow runs and about 1,100 helper agents.
  - 39,679 lines of Python and 11,345 lines of docs for the current leveraged-fund program alone, written before
    any of its rules was scored on data.
- **Diagnosis.** The binding constraint was statistical power, not model capacity.
  - The promotion bar needs a per-episode Sharpe ratio of about 0.56 to 1.17 (D1).
  - The strongest effect found here is about 0.33. The best-documented calendar effect is about 0.17 after costs.
  - Searching more models against that bar mostly finds noise: the best of 1,000 null tests averages t 3.25.
  - I should have computed this before building, not after.
- **Proposed change** (section 4):
  - Fix the policy's form by theory: Kelly sizing on a volatility forecast, and exits as rebalancing bands set by
    costs rather than searched take-profits.
  - Spend data on very few parameters.
  - Adopt sizing rules when their cost is shown to be bounded (non-inferiority), not by superiority.
  - Score live results with an anytime-valid test.
  - Run a power calculation before every build.
  - The expected gain is small, and is stated in 4.6.

## 1. The objective, stated precisely

- **Wealth and decisions.** Wealth W_t, with decisions at the close. A policy maps the information at t to:
  - the exposure e_t, in multiples of the index;
  - the vehicle mix;
  - the take-profit x and the stop s, if any.
- **Target.** Maximize the growth rate g = lim (1/T) E[log(W_T / W_0)], a sum of per-session
  E[log(1 + r + e_t(R_t - r) - costs - drag)].
- **Growth of an L-times daily-reset fund:** g_L = r + L(mu - r) - L^2 sigma^2 / 2 - (L - 1)s - ER
  (`research/fy/docs/THEORY_LETF.md`, Summary item 2).
  - s is the fund's financing spread and ER its expense ratio.
  - The Kelly leverage is L* = (mu - r - s) / sigma^2.
- **Size.** Fractional Kelly; a fraction kappa corresponds to constant relative risk aversion 1/kappa under
  lognormal returns.
- **Constraints.**
  - Long-only ETF positions: plain, 2x and 3x index and sector funds, inverse funds, and 2x single-stock funds.
  - At most 25% of the book in one ticker.
  - Whole shares.
- **Reported with g:** CAGR, maximum drawdown, and P(a year > 0).

## 2. What was done

### 2.1 The protocol applied to every program

1. Pre-register hypotheses, windows, metrics and the multiple-testing family before seeing any result.
2. Develop on DEV only.
   - Log every trial in a registry (the pattern in `src/fearsignal/trading/explore.py`).
   - Gate by StepM/SPA, the deflated Sharpe ratio, and PBO by CSCV.
3. Read an untouched HOLDOUT once.
4. Turn survivors into dated live forecasts, scored by Brier or log loss, or by log growth against a control.
5. Size only after at least 12 independent episodes with |t| >= 2 (the owner's promotion rule).
6. Review the code adversarially and lock it before each read.

### 2.2 Programs and outcomes

| Program | Target | Models | Windows | Outcome | Source |
|---|---|---|---|---|---|
| Model 1, the fear signal | per-name odds of a next-day low 3 or more robust sigmas down; market fear level | HMM plus logistic layers for earnings, volatility and half-days | dev 2023-25, holdout 2026; live | A working risk gauge. Does not predict returns (Hodrick t 0.70). Volatility beats EWMA (QLIKE t -1.30 and -1.35) but adds nothing beyond implied volatility (t 0.97 and 0.82). Prospective read about mid-2028. | README.md; docs/TRADING.md |
| Model 2 v1 and v2 | entries on 134 AI names | rules and random forests; a 215-trial search | dev 2024-25; read once on 2026 | Failed: the five survivors' dev t of 3.16-3.65 became -0.50 to +0.57. Retired 2026-12-08. | docs/TRADING.md; research/trading/v2/LOG.md |
| Insider buying (IB); residual momentum (CW) | entries | rules | dev 2024-25 | IB's t were all negative. CW's t of 1.40 came from one segment, and CW was retired before its read. | research/trading/v2/PLAN_insider.md; research/trading/long/CW.md |
| H_VOL; KT1 | does model 1's volatility beat option prices; are straddles rich | regressions | 2024-26 | Failed (KT1 p 0.24). | research/options/KILL_TEST.md |
| Edge: real-world vs option-implied odds | exits, drops, pressure points, events, supply data | path simulation with jumps and volatility clustering; calibration | dev 2024-25; 2026 confirmation; live from 2026-12-10 | First live week: log score -0.0340 vs the market's -0.0237, on 4 origins, too young to read. Retired with options. | outputs/edge/scores/summary.json |
| ANT single stock | IPO, lock-up, index-add and earnings events | event studies; a lognormal P model | panel 2022-26 | S&P 500 additions "tested" (t 4.81) but untradable, since about 90% of the move is the overnight gap. The P model was no better than a lognormal: stops hit first 51% of the time vs 42% forecast. | research/single/REPORT.md |
| RSI; Reddit ideas | entries | rules | 2022-26 | Nothing passed: RSI's best was p 0.027 before Holm, 0.107 after. | research/rsi/REPORT.md; research/reddit/REPORT.md |
| Levered study: 2x single-stock funds | F + y on 131 names | Kelly/Merton, volatility-managed, 200-day, random forest, LightGBM, MLP, Markov switching, jump model, fitted Q-iteration; 6 exit families | DEV 2022-01..2025-06; HOLDOUT 2025-07..2026-11 | On DEV nothing beat holding the stock except M03 (t 0.13). Its finalist M03F made +27.7% vs +13.8% for holding on HOLDOUT (t 0.91, "promising"); two sell-off months carried it, so it is a market bet (rank IC 0.022). 0 of 23 exits passed. T10 lost money on HOLDOUT. | research/levered/docs/REPORT.md |
| PyTorch round | as the levered study | TimesFM, DMN-LSTM, ALSTM, PPO | DEV | All trailed holding (t -0.34 to -0.62). Stopped before HOLDOUT. | LEARNED.md §1.9 |
| PREREG_LETF (current) | S&P 500 exposure from 1 to 2 through a 1x + 3x fund mix | 8 rules: volatility-state maps (MAP1-2), buy after a -2% day (FEAR1-2), a take-profit (Y1), turn of the month (TOM1), GBM and NN filters (META1-2) | DEV 1986-2018; HOLDOUT 2019-01..2026-11 | Frozen 2026-12-18. 2 of 9 build modules done; stopped by the owner. | research/fy/docs/PREREG_LETF.md |

### 2.3 What it cost

- **Volume.** Commits on 21 days between 2026-11-24 and 2026-12-18:
  - 274 commits;
  - 97 workflow runs with 981 workflow agents, plus 133 standalone agents.
- **Fix commits.** 108 of the 274 commit messages match fix, verify, round, lock, review or amend.
- **Hardening ahead of evidence:**
  - Model 2's prospective test went through 8 review-and-fix rounds before its code lock
    (research/trading/PROSPECTIVE.md). Model 2 was retired on 12-08, before that test produced a read.
  - CW went through 9 fix-and-verify rounds (research/trading/long/CW.md) and was retired before any read.
  - The edge program had 3 amendments in 4 days (A9-A11) and was retired after one live week.
  - The leveraged-fund program has 39,679 lines of Python, 11,345 lines of docs, and a committed daily live runner,
    and none of its rules has been scored on DEV.

## 3. Diagnosis: why there were no results, ranked

**D1. Power, not models, was the binding constraint.**

With n independent episodes and a one-sided threshold c, this is the per-episode Sharpe ratio SR_e a rule needs
(noncentral t, Appendix A):

| Bar | n | SR_e for 50% power | SR_e for 80% power |
|---|---|---|---|
| t >= 2 alone (the owner's rule) | 12 | 0.56 | 0.83 |
| Holm, K = 8, first step (t >= 3.11) | 12 | 0.88 | 1.17 |
| Holm, K = 8 (t >= 3.02) | 18 | 0.70 | 0.92 |
| Holm, K = 8 (t >= 2.81) | 94 | 0.29 | 0.38 |

- **Effects actually available:**
  - The strongest descriptive effect in the repo is buying after a -10% day (S8): SR_e of about
    4.65/sqrt(195) = 0.33, and illiquid names inflate it.
  - The published turn-of-the-month effect after drag and costs has SR_e of about 0.17 (PREREG_LETF §0).
- **What follows:**
  - At n = 12 and t >= 2, an S8-sized effect passes with probability 0.23.
  - The frozen plan's own §7.6 says the chance that any of its 8 rules is sized within 18 months of its HOLDOUT read
    is below 1%.
- **Searching makes noise look like signal.** The expected best t among N null tests:

  | N | Expected best t |
  |---|---|
  | 30 | 2.04 |
  | 292 (the levered study's K) | 2.88 |
  | 1,000 | 3.25 (95th percentile 3.91) |

  Model 2's survivors, with dev t of 3.16-3.65 that read -0.50 to +0.57, are exactly that.
- **Consequence.** Most programs were set up so that the likely outcome was "nothing passes", or a false positive
  that fails its holdout. A power calculation before each build would have shown it.

**D2. Most modelling went into a second-order term.**
- **Kelly arithmetic.** Growth is g(f) = f mu - f^2 sigma^2 / 2, and Kelly sets f* = mu / sigma^2.
  - If the variance is misestimated by a factor 1 + eps, the growth kept is 1 - (eps/(1 + eps))^2: 0.992 at 10% and
    0.972 at 20%.
  - If the drift is misestimated by a factor 1 + delta, the growth kept is 1 - delta^2: 0.75 at 50% and zero at
    100%.
- **Drift is barely estimable.** Over 30 years at sigma 16%, the standard error of the mean excess return is
  2.9%/yr, against a premium of about 5%. So a delta of 0.5 is about one standard error.
- **Where the effort went.** Model 1, the volatility layers, H_VOL and M07 all improved the term that matters
  least. M07 is the clearest case: better volatility, worse growth.

**D3. Exits were searched, although theory decides them.**
- **Theory:**
  - With i.i.d. returns, the growth-optimal policy holds a constant fraction (Merton 1969; Samuelson 1969).
  - By optional stopping, no exit rule changes the expected value of a martingale.
  - Stops help only with positive serial correlation (Kaminski & Lo 2014), and take-profits only with mean reversion.
- **The repo confirmed this at length:**
  - 0 of 23 exits beat their controls.
  - Mean log return per trade = 0.041 - 0.0040 x days held (R^2 0.78).
- **With trading costs**, the optimal "sell at +x%" is the edge of a no-trade band around the target exposure
  (Davis & Norman 1990). The band's width follows from costs and volatility, and scales as cost^(1/3) for small
  costs (Janecek & Shreve 2004). Nothing needs searching.

**D4. Infrastructure came before evidence** (section 2.3). Locks, provenance checks and review rounds are worth
paying for once a rule has passed a cheap screen, not before.

**D5. Too many avenues, short windows and restarts.**
- About ten programs ran in 25 days.
- Most used 2022-26 or 2024-25 windows. Those hold one or two market regimes, so they contain few independent
  sell-offs.
- Several programs stopped part-built (the PyTorch round, edge, PREREG_LETF phase B). Their fixed costs
  (pre-registration, review, data) were paid without a read.
- I did not state the switching cost before each pivot.

**D6. Machine learning was used where the sample cannot support it.**
- Out-of-sample predictability of daily returns is near zero here: M01 R^2 -0.038 and IC 0.002; M03 R^2 +0.002.
- Positive out-of-sample R^2 is documented with tens of thousands of stocks over decades (Gu, Kelly & Xiu 2020), not
  131 names over 875 sessions.
- Deep and foundation models (P02-P07) trailed holding.

**D7. Decisions were taken on samples too small to carry information.**
- The edge program was judged on 4 live origins, and a block-bootstrap bug put its standard error at about 1e-19.
- The ANT model was judged on 28 resolved rows.
- Neither sample could separate the model from the market.

**Worth keeping:**
- **The daily-reset identity** holds on 69 actual 2x funds (slope 1.009, R^2 0.995), so drag can be computed rather
  than estimated.
- **Negative results that prevent losses:**
  - 2x single-stock funds held for weeks: the stock grew 28.4%/yr vs 4.2%/yr for the fund on DEV.
  - A +20% resting sell order on 2x funds: -7.7% log per trade (t -2.42).
  - A 200-day rule on 2x single-stock funds: -34.3%/yr (t -2.48).
  - Buying after drops is clustered market beta: hedged t -0.11.
- **Tools:**
  - the trial registry and the multiple-testing suite (SPA, StepM, PBO/CSCV, DSR);
  - the leveraged-fund panel, with S&P 500 data from 1954;
  - model 1 as a working risk gauge.

## 4. Proposed strategy, for assessment

### 4.1 The default policy, which needs no new evidence

- Hold broad index exposure at the shrunk Kelly level: about 1x the S&P 500 at a 5% excess-return prior
  (THEORY_LETF §A.2).
- Hold the AI thesis only as a tilt at or below 1x (`research/fy/docs/THESIS.md` §6).
- Hold no 2x single-stock fund for more than a few days.

Every rule below must beat this default in log growth.

### 4.2 A policy form fixed by theory, with few free parameters

**Exposure: e_t = clip(kappa x mu_bar / sigma_hat_t^2, e_min, e_max).**
- **mu_bar** is a constant prior for the excess return. It is not forecast, because D2 shows drift is the costly term
  and our data cannot estimate it.
- **sigma_hat_t** is a standard volatility forecast, HAR-RV or the VIX. Model 1's measured gain over EWMA is second
  order (D2).
- **kappa** is the fractional-Kelly haircut for estimation risk (Kan & Zhou 2007). At kappa = 1/2 and mu_bar = 5%:

  | Volatility | Exposure |
  |---|---|
  | 11% | 2.07 |
  | 15.8% | 1.00 |
  | 20% | 0.62 |
  | 30% | 0.28 |

- **e_max = 2** is the most a 1x + 3x mix allows under the 25% per-ticker cap (PREREG_LETF §4.4).
- **e_min** is the owner's call. The frozen plan uses 1; Kelly says go below 1 in stress.
- MAP1 and MAP2 in the frozen plan are two-state versions of this rule.

**Vehicle.** The 1x + 3x mix, with w = (e - 1)/2 in the 3x fund. Never a 2x fund diluted with cash (PREREG_LETF §4.1).

**y, "sell at +x%".** This is the upper edge of the no-trade band around e_t, computed from costs and sigma_hat_t.
- As the index rises, the 3x leg's share grows and exposure drifts above target. The band's upper edge is the
  take-profit.
- The lower edge buys back.
- The band for this two-leg book still has to be derived (gate G0).

**No separate stops.**
- When sigma_hat_t jumps, e_t falls. That does a stop's job without a stop's gap risk.
- Stops after drops cost money here: they hit 30.1% of the time vs 49.7% under a martingale (t -3.83).

**Who pays.**
- MAP is risk management, so nobody needs to pay for it.
- FEAR bets that forced sellers pay liquidity providers (Nagel 2012).
- TOM bets on month-end payroll and pension flows (McConnell & Xu 2008).
- MAP and FEAR are opposite bets on drop days: MAP cuts exposure, FEAR adds it. The data decide between them.

**Prior evidence, stated honestly.**
- Volatility-managed market exposure is published (Moreira & Muir 2017).
- It is contested out of sample (Cederburg, O'Doherty, Wang & Yan 2020; Liu, Tang & Zhou 2019).
- It failed on single-stock 2x funds here, where drag dominates: T04, -7.8%/yr (t -0.79).

Hence the decision rules in 4.3.

### 4.3 Evidence and decision rules

- **Sizing rules are adopted by non-inferiority, not superiority.** MAP and its continuous form are adopted if, at 95%
  confidence, the rule:
  - costs less than 2%/yr of log growth against the 1x default; and
  - lowers the maximum drawdown.

  This is the frozen plan's adoption route (PREREG_LETF §9.5). Superiority on 12-14 HOLDOUT cycles is out of reach:
  the formula t is 0.38-0.47 (§7.6). Testing for it wastes the read.
- **Entry signals keep the superiority bar.** FEAR, TOM and any new entry signal are built only if the power gate
  (4.5) passes at a published or mechanism-based effect size.
- **More data rather than more models.** S&P 500 data from 1954 (already on disk) and long US and foreign index
  series add volatility cycles.
  - Caveat: they overlap the samples of the papers that motivated MAP and TOM (PREREG_LETF §3.4), so they test
    replication, not discovery.
- **Live evaluation with an anytime-valid test.**
  - A betting e-process on bounded per-episode excess returns (Waudby-Smith & Ramdas 2024) can be checked daily
    without inflating false positives.
  - It would run alongside the owner's rule of 12 episodes with |t| >= 2.
  - It does not create power. It only removes the penalty for looking often.

### 4.4 Machine learning only where the sample supports it

- Use ML for volatility and state, where volatility clustering is strong. Do not use it for daily direction on
  2022-26 single-name panels.
- Pool across long samples with many series.
- Fix hyperparameters in advance and use purged, embargoed walk-forward cross-validation (Lopez de Prado 2018).
- Report out-of-sample R^2 against a zero forecast, and growth against the control.
- In the frozen plan only META1-2 use ML, and they filter TOM1. Run them only if TOM1 shows a base effect on DEV.

### 4.5 Compute discipline: gates with budgets

| Gate | Work | Budget | Stop if |
|---|---|---|---|
| G0 | mechanism (who pays), published effect size, power at the episodes available | one script and one page; no agents | power is below 0.3 at the published effect |
| G1 | DEV screen of the registered variants only | one vectorized script; at most a day | the plan's DEV kill rules fire |
| G2 | one adversarial review of the evaluator | one round; a second only for blocking defects | - |
| G3 | the one HOLDOUT read | one run | labels per the plan |
| G4 | live paper log with the e-process | a cheap daily script | the futility bound is crossed |

- No new program starts while another is between gates.
- Before any pivot, state its cost and what it abandons.
- Live runners and code locks are built only after G3.

### 4.6 What I would run next, if approved, and what to expect

1. **G0 for the adoption route.** Compute its power; the frozen plan gives none. If it cannot conclude either way on
   HOLDOUT, skip to step 3.
2. **A narrowed DEV run.** Finish only the evaluator, run MAP1, MAP2 and TOM1 on DEV, then the one HOLDOUT read.
   - Variants not read enter Holm with p = 1 (PREREG_LETF §0), so running a subset stays within the frozen plan.
   - Skip FEAR1-2 and Y1, whose HOLDOUT is partly seen.
   - Skip META1-2 unless TOM1 passes DEV.
3. **A live paper log** of the 1x default and of any rule adopted in step 2.

**Expected value, stated now.** At plausible effect sizes, a rule here adds tens to a few hundred dollars per
$10,000 a year, against a yearly standard deviation of $500-$800 (PREREG_LETF §0, §7.6).
- The main source of growth remains the equity premium itself.
- The realistic gain from this work is avoiding losing rules, and running leverage only while volatility is low.

## 5. Questions for the reviewer

1. Is log growth with fractional Kelly the right formalization of "maximize principal"? Should a drawdown limit be
   explicit?
2. Is the power argument in D1 right? Does it imply that the rule of 12 episodes with |t| >= 2 cannot confirm
   realistic edges on this data? Is the betting e-process a sound complement?
3. Is it sound to fix exits by theory (cost bands, no stops) for daily-reset funds with overnight gap risk?
4. Is non-inferiority adoption legitimate for sizing rules, or does it lower the bar too far?
5. Do pre-1986 and foreign index data add usable evidence, given regime change, dependence across markets and
   overlap with the literature?
6. Which of the 8 frozen variants, if any, are worth their compute?
7. What else would you cut?

## Appendix A. How the section 3 and 4 numbers were computed

Run with `/home/user/.venv-edge/bin/python -I`, seed 20261219:

```python
import numpy as np
from scipy import stats

def need(n, c, power):  # per-episode SR_e at which P(T_{n-1} >= c) = power
    lo, hi = 0.0, 5.0
    for _ in range(80):
        m = (lo + hi) / 2
        p = stats.nct.sf(c, n - 1, m * np.sqrt(n))
        lo, hi = (m, hi) if p < power else (lo, m)
    return (lo + hi) / 2

for n, c in [(12, 2.0), (12, 3.11), (18, 3.02), (94, 2.81)]:
    print(n, c, round(need(n, c, .5), 2), round(need(n, c, .8), 2))
print(stats.nct.sf(2.0, 11, 0.33 * np.sqrt(12)))             # 0.227: an S8-sized effect at n = 12
rng = np.random.default_rng(20261219)
for N in (30, 292, 1000):                                    # best t among N null tests
    m = rng.standard_normal((4000, N)).max(axis=1)
    print(N, m.mean().round(2), np.quantile(m, .95).round(2))
for e in (.1, .2, .3): print(e, 1 - (e / (1 + e)) ** 2)    # growth kept, variance error
for d in (.25, .5, 1.): print(d, 1 - d ** 2)               # growth kept, drift error
print(0.16 / np.sqrt(30))                                    # SE of the mean excess, 30 years
for s in (.11, .158, .20, .30): print(s, 0.5 * 0.05 / s ** 2)  # half-Kelly exposure at a 5% prior
```

Repo counts: `git log --oneline | wc -l` (274), with the same piped through
`grep -ciE "verif|round|lock|fix|review|amend"` (108); `wc -l` over `research/fy/docs/*.md` and
`research/fy/code/**/*.py`. Agent counts come from the session's workflow journals, which are outside the repo.

## Appendix B. References

- Cederburg, O'Doherty, Wang & Yan (2020). On the performance of volatility-managed portfolios. *J. Financial
  Economics* 138(1).
- Davis & Norman (1990). Portfolio selection with transaction costs. *Mathematics of Operations Research* 15(4).
- Gu, Kelly & Xiu (2020). Empirical asset pricing via machine learning. *Review of Financial Studies* 33(5).
- Janecek & Shreve (2004). Asymptotic analysis for optimal investment and consumption with transaction costs.
  *Finance and Stochastics* 8.
- Kaminski & Lo (2014). When do stop-loss rules stop losses? *J. Financial Markets* 18.
- Kan & Zhou (2007). Optimal portfolio choice with parameter uncertainty. *JFQA* 42(3).
- Liu, Tang & Zhou (2019). Volatility-managed portfolios: does it really work? *J. Portfolio Management* 46(1).
- Lopez de Prado (2018). *Advances in Financial Machine Learning*. Wiley.
- McConnell & Xu (2008). Equity returns at the turn of the month. *Financial Analysts Journal* 64(2).
- Merton (1969). Lifetime portfolio selection under uncertainty. *Review of Economics and Statistics* 51(3).
- Moreira & Muir (2017). Volatility-managed portfolios. *J. Finance* 72(4).
- Nagel (2012). Evaporating liquidity. *Review of Financial Studies* 25(7).
- Samuelson (1969). Lifetime portfolio selection by dynamic stochastic programming. *Review of Economics and
  Statistics* 51(3).
- Waudby-Smith & Ramdas (2024). Estimating means of bounded random variables by betting. *JRSS B* 86(1).

Repo files: `research/fy/docs/LEARNED.md` (every test), `research/fy/docs/PREREG_LETF.md` (the frozen plan, with
its sha256 in `research/fy/results/PREREG_LETF.sha256`), `research/fy/docs/THEORY_LETF.md`,
`research/fy/docs/THESIS.md`, `research/levered/docs/REPORT.md`, `docs/LIVE.md`.
