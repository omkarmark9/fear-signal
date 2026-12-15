# ANT single-stock study: checker's report

An independent checker re-derived the study's numbers from the raw downloaded data with its own code, without
importing the study's analysis scripts, then a second pass tried to refute each label. Written 2026-12-15 before
the open. The checker's scripts and outputs stay with the study's working files; the numbers below are theirs.

## Part 1: tier-1 tests

**Re-derivation.** All 11 tier-1 tests and their companions were rebuilt event by event. P2, P3, P4, P7, P8, P9,
P10, P11 and the index-deletion companions match to rounding (most to six significant figures); P1 and P5 match
exactly. Two differ:

- **P6 (first report run-up):** under Amendment 5's earnings-timing rule the checker gets 25 episodes, +2.03%,
  t 1.99 against the study's 27, +1.74%, t 1.95. Both are *promising*; the label does not change (Holm 0.267).
- **P1 dose-response:** the checker's dose base differs; the fit is not used by the study.

Holm, Bonferroni and Benjamini-Hochberg adjustments and every label recompute exactly from the 11 p-values.

**Refutation pass, label by label.**

| Test | Label | Survives? | Strongest objection |
|---|---|---|---|
| P3 S&P add | tested | yes, but untradable | About 90% of the effect is the overnight gap after the evening announcement; from the next close +0.33% (t 0.58). |
| P10 overnight premium | tested | borderline | Dropping one name (BETA) gives t 2.82, Holm 0.024, above the 0.0228 bar; a delete-one-name jackknife gives Holm 0.038. |
| P2 Nasdaq-100 add | promising | yes | 94% is the announcement gap; from the next close +0.19% (t 0.18). |
| P4 post-inclusion | promising | **no** | Rests on SPCX and TPL; without them +0.08% (t 0.07). |
| P6 first report | promising | yes, thin | Dropping the 2 largest of 27 episodes gives +0.96% (t 1.24). |
| P7 fear trigger | promising | yes | Entry at the trigger close is not possible (VIX settles at 4:15 pm); next close +1.23% (t 0.40). |
| P8 10%+ reversal | promising | **no** | Changes sign under every cleaning. |
| P9 earnings drift | promising | **no** | Event-level mean has the wrong sign; three of five years negative. |
| P11 post-IPO alpha | promising | yes | A 2026 effect; before 2026 about zero. |

With P2 and P3 measured on their tradable windows, P10 is the only tested effect, and it does not apply to a
listing of ANT's size.

**Data issues found.**

- **Ticker collision:** the index table's ANSS (Ansys, deleted in July 2025) was priced in one panel file with
  the series of a 2026 fund on ANT that reuses the symbol. Two of its moves entered P8, which fails anyway.
- **Failed banks:** SBNY carries only its post-failure over-the-counter series (median price $0.70); FRC and
  SIVB are missing. This flatters every rebound result (see part 2).
- **Merge defect:** the project's daily file has empty rows on 2026-12-10 for 146 tickers, which masked valid
  bars from another panel file for about 67 AI names on that day. It affects only events on Dec 10-11.
- **Pre-registration slip:** section 0 says the expected maximum of 30 noise |z| is "about 2.05"; it is 2.32
  (2.04 is the signed maximum). Corrected in Amendment 7.
- **Not reported:** the BMP test with the Kolari-Pynnonen adjustment (a listed secondary), and the volume rule's
  accuracy (84.9% on the IPO panel's reports with known timing; the study's own measure is in Amendment 7).

## Part 2

### K1: the ANT forecasts against the option chain

34 checks: 24 match, 10 differ. What differed and what was done:

| Finding | Effect | Resolution |
|---|---|---|
| The Jan 29 market odds came from a weekly whose quotes were $3-6 wide | Row 011's market 0.452 was 3-4 points below both the monthly interpolation and the weighted paths | Rows 010-012 superseded by 080-082, using total variance interpolated between the Jan 15 and Feb 19 monthlies (0.489 for row 011). |
| The market's expected exit returns were not the optional-stopping fair value (4 of 16 brief exits off by 0.25-0.74 points) | The market's expected return was wrong in the value rows | All 16 exit value rows superseded by 083-098, using the fair value under the option-implied measure. |
| The earnings reaction was on Feb 25 in the paths but on Feb 24 in the forecast text | Trigger row 077 excluded the wrong session | Row 099 (excludes Feb 25: 0.680) supersedes 077; the grader defines the reaction session. |
| The Feb 24 exits end the session before the assumed reaction | If the report came a day earlier, their stop odds would be up to 1.8 points higher | Kept; consistent with the Feb 25 assumption, which the forecast metadata now states. |
| The conditional forecast's trigger, QQQ rule and window end were ambiguous; Mar 26 2027 is Good Friday | Row 078/079 could not be graded unambiguously | Rows 100-101 define the trigger (first qualifying session), QQQ close-to-close, unadjusted closes and a Mar 29 window end; the market number is a snapshot at the trigger close. |
| Volatility rows 074-075 count the Dec 14 to Dec 15 return | Starting at the Dec 15 close instead moves row 074 from 0.468 to 0.452 | Kept as logged; the grader measures from the as-of close (Dec 14), as the model did. |
| Thresholds printed rounded ($147.85) but computed unrounded ($147.852) | At most one path in 40,000 | Kept; noted. |
| Fund exits need the entry value, the fill series and the half-spreads | Gradeability | The rows name the Dec 14 close (funds: Dec 14 NAV) as entry; the half-spreads are 5 bp (stock), 4 bp (ANUU) and 8 bp (ANDD). |
| The weighted market paths are a martingale only at six dates, and the solver hit its iteration limit | Path quantities between those dates carry small drift errors (down to -0.26%) | Terminal odds use the closed-form smile; each exit row records its optional-stopping error in its notes. |
| The forecast log changed during the check (row 079 was added) | Row counts | None needed. |

### K2: the drop rebound and tier 2

21 checks: 15 match, 4 differ, 2 could not be checked.

- **Matches:** the all-names S8 trades (3,916, identical ticker-date sets, largest difference 9e-16), the $1B
  subset, the calm/volatile labels (0 disagreements with FRED's VIX), StepM's 8 of 360 cells, the deflated Sharpe
  ratio 0.224.
- **ADV definition (K2-1c):** the trades file averaged dollar volume through day 0; the pre-registration says
  through day -1. Under the pre-registered rule there are 546 trades (mean +4.19%); the 22 trades admitted only
  by day-0 volume averaged +0.35%. The logged forecast (row 100) uses the pre-registered rule.
- **Listing age (K2-4b):** liquid young listings (< 250 sessions) show no rebound: 55 trades, 43.6% up, episode t
  0.27, against seasoned listings' t 3.43. This was found after the results were seen, so it is post hoc; it is
  ANT's class, so it is logged as its own forecast (row 101).
- **Hindsight universe (K2-6d):** names selected at the time give episode t 2.97 (+2.32%); names known only with
  hindsight give t 5.04 (+4.96%). The liquid at-time names keep t 2.69.
- **Illiquid names (K2-6e):** without names trading under $10M a day or priced under $5 the episode mean falls
  from +3.91% to +2.17% (t 3.23).
- **Method concerns:** regime splits re-form episodes inside each regime (140 + 83 against 195 pooled), and on the
  pooled episodes the calm/volatile difference is not significant (Welch t 0.55); about 43% of the liquid edge is
  the first overnight gap; two episodes (2026-10-30 and 2026-11-20) carry about half of the liquid returns; a
  survivorship stress for failed banks takes the liquid t to 0.7-1.7.

### K3: the price model's calibration

17 checks: 14 match, 3 differ.

- **Reproduced exactly:** all 207 numbers of the out-of-sample file (coverage, PIT, Brier, calm and volatile), the
  barrier frequencies, ANT's volatility state (Yang-Zhang 1.031 over Dec 1-14, state ratio 1.83) and the 66 event
  overlays (total log shift -0.046 by Mar 19), which the simulated paths carry within Monte Carlo error.
- **No skill, calm or volatile:** against the two lognormal benchmarks the model's CRPS wins only at 4 sessions in
  calm markets (t -2.16, Holm 0.57) and ties elsewhere; barrier Brier differences are within noise. All three
  forecasters under-predicted stop-outs by 7-10 points (model -9.8, SE 5.1), so part of the miss is the 2022-26
  IPO sample itself.
- **Why the model is more bearish than the market:** at Jan 29 and Mar 19, in medians and in P(close >= today),
  about 50-60% of the gap is the event overlays (lock-up and index priors), about 40% is shape (the market's
  heavier left tail against the model's thinner one) and about 10% is higher central volatility. The overlays
  were never part of the out-of-sample test, and the lock-up dose fit behind them is weak (13 events, slope of
  the wrong sign; the largest unlock is clipped to zero effect). The gaps are unvalidated priors, not an edge.
- **Differences:** the VIX input was hard-coded at 24.0 against the Dec 14 close of 24.50 (median vol +0.0003);
  the production volatility regression takes its inputs one session later than the out-of-sample script (not
  refitted; expected small); and trigger row 077 used the wrong earnings session (a blocker, already resolved:
  row 099 equals the checker's 0.680 exactly).
- **Method limits:** leave-one-year-out is not a real-time test (other-year IPOs in the fit trade during the
  held-out windows); the recipe was chosen with the whole panel and ANT in view; 76 IPOs in 35 month clusters give
  low power; and the choice of volatility estimator matters (Yang-Zhang is 46% above close-to-close over the same
  10 sessions, which moves the Dec 18 and Dec 31 forecasts most).
