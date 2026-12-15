# Single-stock study: code guide

Research only. Nothing in this folder places, routes, changes or cancels an order. `tickets.py` writes
human-readable drafts marked DRAFT - NOT SENT; a person decides and places any order.

The study looks for an edge in one stock (first case: ANT, with its 2x long fund ANUU and 2x inverse fund
ANDD), using 2022-26 analog panels: US IPOs raising $1B or more ($0.5-1B as a robustness panel), Nasdaq-100 and
S&P 500 additions and deletions, US single-stock 2x fund pairs and the project's 134-name AI universe. The plan,
hypotheses, windows and labels were written before the results: `PREREG.md` (amendments are appended, never
edited).

## Documents

| File | What it holds |
|---|---|
| `REPORT.md` | The study's results and bottom line |
| `PREREG.md` | The plan, written before the results; amendments are appended (Amendments 7 and 8 record errata and post-results changes) |
| `CALENDAR.md` | ANT's dated events through 2027 with sources, the players at the key dates through March 2027, and the study's trade or no-trade call |
| `FAILURES.md` | Every idea that did not become a rule, with its numbers |
| `CHECKER.md` | The independent checker's re-derivation and refutation pass |
| `analysis/` | The scripts that produced the numbers (see its README) |

## Modules

| File | What it does |
|---|---|
| `levmath.py` | Daily-reset fund NAV and costs; the exact log-NAV split into a power claim and short realized variance (the "drag" L(L-1)/2 x variance); growth-optimal leverage with estimation error; barrier odds (closed forms and on simulated paths); Black-Scholes, SVI smiles, risk-neutral densities (Breeden-Litzenberger), first passage under the market measure; Kelly on samples. |
| `paths.py` | Daily open/high/low/close paths: GJR-GARCH with Student-t shocks, Kou gap jumps, an overnight/intraday split, Brownian-bridge highs and lows, an IPO-age volatility term, event overlays; plus the panel fitter. The drift is compensated exactly, so the expected return of a session equals the stated drift. |
| `events.py` | Event studies: abnormal returns against QQQ with shrunk betas, non-chaining episodes (the unit of independence), episode t-tests, sign tests, wild cluster bootstrap, Holm / Bonferroni / Benjamini-Hochberg, StepM, calendar-time alpha, regime tags. Needs `statsmodels` for the calendar-time regression. |
| `backtest.py` | Daily-fill backtester: entry at the signal close plus half the spread; a GTC target fills at the limit, or at the open when the open gaps through it; the stop triggers on the close, so a gap through it is realized; time exits; synthetic funds rebuilt from each entry; long calls and puts, covered calls and cash-secured puts. |
| `tickets.py` | Draft tickets (text and JSON) from a decision. Long-only and options level 2: refuses short sales, sell-to-open legs, spreads and margin. Capital and caps come from a private config file passed as an argument; neither is copied into a ticket. |
| `grade.py` | Grades the dated forecast log `outputs/single/forecasts.csv` as outcomes arrive and appends one row per forecast to `outputs/single/grades.csv`: Brier and log loss for the model and the market, skill = market loss minus model loss. A conditional forecast's market number comes from a snapshot taken at its trigger close (`outputs/single/market_snapshots.csv`, pass `--iv` with the at-the-money implied vol on that day); a superseded row is graded but left out of the summaries; a row whose window has the first report in the wrong place once the date is announced is void (PREREG Amendment 8). Never edits the forecast log. |

## Running

```
PYTHONPATH=. python -m research.single.grade --dry-run          # what would resolve now
PYTHONPATH=. python -m research.single.grade --bars bars.csv    # grade from a bars file (date,ticker,open,high,low,close)
python -B research/single/tests/test_levmath.py                 # each module's tests run as a script
PYTHONPATH=. python -m pytest research/single/tests/test_grade.py
```

Tests: levmath 16, paths 15, events 14, backtest 13, tickets 6, grade 15. `test_events.py` needs `statsmodels`. They use synthetic data with known
answers; none downloads anything.

## The forecast log

`outputs/single/forecasts.csv` is append-only. Each row is one dated prediction made before its outcome:
the model's probability, the market's (from option prices where one exists), the model version and the
scoring rule. A correction is a new row that names the row it supersedes; the old row stays and is graded too.
A rule is promoted to sizing trades only after it beats the market's odds live over at least 12 independent
episodes with |t| of at least 2.
