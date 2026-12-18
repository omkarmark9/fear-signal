# D3. Operations and hygiene of the daily leveraged-fund runs

Design, written 2026-12-18 between 01:45 and 03:30 ET. Forecast only: nothing here places, changes, reviews or cancels
an order, no Robinhood order, review, approval, account or position tool is ever called, and there is no option data
anywhere.

**What this covers.** How each run gets its data (section 1), the one declared path to post-2018 data and the tests
that hold it to its word (section 2), the files and what happens when something fails (section 3), the time budget
(section 4), the scheduled tasks (section 5) and the tests the builders write (section 6). D1 (the forecaster) and D2
(the 3:25pm decision, the rows and the message) are the sibling designs. Section 8 lists where this design differs
from them and what the orchestrator has to choose.

**Read for this design.** research/edge/README.md; research/fy/docs/LETF_DATA.md, ENGINE_LETF.md, LEARNED.md (section
0) and the headings of THEORY_LETF.md section 4; research/fy/code/guard.py and letf_data.py; research/live/rh_bars.py,
earnings_pit.py and livecal.py; research/edge/edgerun.py; research/trading/long/cw_lock.py (the run lock);
src/fearsignal/universe.py; D1_forecaster.md and D2_decision.md; the stored prompts of model 1's routines and of the
ANT grading (read-only); the Robinhood tool schemas. Section 9 is the hygiene record.

**Conventions.**
- Times are New York time (ET) unless marked UTC.
- T is the run's entry session (D2 2.2). Both of a day's runs carry it: `<T>_am` and `<T>_pm`.
- RH is the Robinhood connector (read tools only). Yahoo is yfinance.
- `PY` is `/home/user/.venv-edge/bin/python -I` for every run step (it reads downloaded data, so `-I`). Tests run
  with `.venv/bin/python -m pytest`. Both environments have numpy 2.5.5, scipy 1.18.1, pyarrow 26.0.1 and
  yfinance 1.8.0; pandas is 3.1.2 and 3.1.1. Nothing is installed into either.
- Model 1 means the fear-index routines that fire into the same session: the 06:12 pre-open run (with its retry
  about 75 minutes later, scheduled only before 08:20), the 08:38 backstop and the 16:47 close evaluation. The ANT
  grading fires at 17:23.

---

## 0. Decisions at a glance

| # | Question | Decision |
|---|---|---|
| 1 | Where the runs execute | In the existing persistent session that model 1's routines use. data/raw exists only on its disk, its transcript path is known, and its turns are serialized, so an fy run never overlaps a model 1 run: there is no concurrent git, Yahoo or Robinhood use. Operating rule: no long work in that session 07:25-08:20 and 14:40-15:20 ET on sessions. A fresh-session watchdog at 15:12 tells the owner when the pm file is not on the remote |
| 2 | Schedule | am at 07:31 (after model 1's 06:12-07:20 window; lands about 07:40; no start after 08:20). pm at 14:53 (lands about 15:00, target 15:15; no start after 15:35; nothing written at or after 15:50). Weekly on Saturday at 12:41. Half days: a one-shot pm at 11:53. No evening run |
| 3 | Robinhood calls | am: day bars of the funds (`split`) and of the underlyings and proxies (`all`) in batches of at most 75, over a window that covers every open row; VIX day bars; three 31-day earnings-calendar calls; fundamentals. About 12 calls in one message. pm: quotes in batches of at most 75 and one index-quote call (VIX, SPX, NDX), about 5 calls. The pm repeats the am's calls only if the am failed |
| 4 | No retyping | `fyctl.py <am\|pm> start` writes a plan and prints every call's exact input. The agent makes the calls in one message. `finish` finds them in the session transcript by exact input match, decodes inline and saved-file results, checks their shape and saves them verbatim under data/raw/letf/live/rh/. Nothing is ever overwritten |
| 5 | Yahoo | The am run appends new bars to data/raw/letf/bars (incremental, at most 5 minutes). A split or a level change in the overlap triggers that symbol's full download, and the old file goes to an attic. A full refresh runs weekly. Yahoo is never called in 06:00-07:20 or 16:40-17:50. It is the fallback when RH data are missing |
| 6 | Merging | Returns are spliced within one source; levels are never mixed across sources. RH is primary for the latest sessions (as for model 1), Yahoo for the long history and as the fallback after two sessions. Interpolated bars are dropped. Funds use `split` prices, underlyings total returns. Corporate actions are detected three ways |
| 7 | State read | research/fy/live/state_read.py is the only code that reads post-2018 market data for a forecast. It reads raw files directly with a cap per purpose (underlyings 1,260 sessions, funds 63, VIX 60, rates 10), returns only listed state scalars, and writes a line to research/fy/results/live_state_reads.jsonl for every read. research/fy/live/resolve.py is the second declared path (LIVE fund bars after an entry, for scoring only), logged in live_resolution_reads.jsonl |
| 8 | Proof | An end-to-end synthetic run with recorders on guard.check_window and every guarded loader fails on any date past DEV_END. Also: an import-graph and raw-read lint, the caps, an output whitelist, a canary test that plants known period returns and finds none in any output, a no-look-ahead test, and check_window's signature pinned |
| 9 | Files | outputs/fy/runs/`<T>_<am\|pm>`.csv, `.grid.csv.gz` (pm), `.run.json`, `.msg.txt`; outputs/fy/letf_forecasts.csv (append-only, one row per scored forecast); outputs/fy/letf_scores.csv (append-only, one row per run and score scope, written when complete, with no outcome categories and no realized returns); ledger.jsonl (hash-chained), promotion.json, market_log.csv, ops_log.csv. Outcomes stay in a closed, git-ignored store that only the scorer reads |
| 10 | Integrity | Write to a staging area under data/raw; seal by `os.replace`, then a ledger line, which is the commit point. Logs are appended by a verified-prefix rewrite. A rerun never rewrites a logged row: it adds rows with new ids and `supersedes`. A flock plus a lease locks the run, and a phase record resumes a run after a crash |
| 11 | Commits | Explicit paths only (outputs/fy and the two read logs); never data/raw; never research/live, config or src/fearsignal; never delete .git/index.lock. Push main and claude/fear-index-ai-stocks-ist8aa as model 1 does. A non-fast-forward rejection stops the run and tells the owner |
| 12 | Time | Measured here (4 cores): the forecaster's synthetic core costs about 0.35 s per fund for D1's 40-exit grid and 0.9 s for D2's 60-exit grid to 63 sessions, single core, both engines, N = 20,000; 4 workers are 3.6 times faster. With a fourfold allowance the pm forecast takes 2-4 minutes and the whole pm run 3-5 minutes (under 12 at the planning bounds). N = 20,000 paths per engine and underlying, with a declared degrade ladder |
| 13 | Tests | The parser on recorded real result shapes with synthetic values; refresh and merge with a fake yfinance; the hygiene tripwires; atomicity with crash injection; locks; deadlines, half days and daylight saving; git against a temporary bare remote; timing; two rehearsals before go-live |

---

## 1. Data flow

### 1.1 Sources and their roles

| Data | Primary | Check or fallback | Run | Notes |
|---|---|---|---|---|
| Fund day bars | RH `get_equity_historicals`, `split` | Yahoo bars/`<F>`.parquet | am | The newest bar is provisional until a later one exists (RH's guide: the most recent bar's close is not the official settled close) |
| Underlying and proxy day bars | Yahoo long history, with RH `all` for the latest sessions | each other | am | Total return |
| Today's provisional prices | RH `get_equity_quotes` | Yahoo intraday prices | pm | D2 2.3's `px_ref` rule |
| VIX | Yahoo ^VIX daily (the DEV reference series); RH `get_index_quotes` intraday | RH VIX day bars (check) | am, pm | The official close is at 16:15 |
| VIX3M, VXN | Yahoo daily; Yahoo intraday at the pm | the previous close, flagged | am, pm | RH does not serve them (`get_indexes`, 2026-12-18) |
| SPX, NDX | RH `get_index_quotes` (cross-check) | | pm | RUT is restricted on RH; D2 uses IWM as its proxy |
| T-bill rate | rates.parquet (FRED DTB3, then Yahoo ^IRX) | the last value, flagged after 5 sessions | am | |
| Earnings dates | RH `get_earnings_calendar` | the previous snapshot, flagged | am (pm if the am failed) | Point in time |
| Distributions | Yahoo's dividend column; RH fundamentals' dividend fields (D2 4.6) | | am | December is distribution season |
| Splits | Yahoo's split column; RH bars compared call to call; the pm quote's `previous_close` against `adjusted_previous_close` | | am, pm | 315 of the data set's 464 split events are reverse splits |
| Universe | the weekly build (D2 section 1) | | Saturday | |

### 1.2 The day, with model 1 and the ANT grading

| ET | What | Network |
|---|---|---|
| 06:12 | model 1 pre-open (may schedule one retry about 75 minutes later, only before 08:20) | RH, Yahoo |
| 07:31 | **fy am run** (waits while any other turn runs) | Yahoo (after 07:20), RH |
| about 07:40 | am sealed, committed, pushed; scores; message | |
| 08:20 | am: no start after | |
| 08:25 | am: no new phase after, except seal, publish and the message (resolution and scoring wait a day) | |
| 08:38 | model 1 backstop | RH, Yahoo |
| 09:25 | am: nothing written after (D2) | |
| 14:53 | **fy pm run** | RH; Yahoo (two symbols) |
| about 15:00 | pm sealed, pushed, message (target 15:15) | |
| 15:12 | watchdog (fresh session) checks the remote | git only |
| 15:25 | the owner's decision | |
| 15:35 | pm: no start after | |
| 15:50 | pm: nothing written at or after | |
| 16:47 | model 1 close evaluation | RH, Yahoo |
| 17:23 | ANT grading | RH |
| Saturday 12:41 | **fy weekly** | Yahoo; RH metadata |

**Why there is no evening run.**
- RH publishes a session's day bars name by name for hours after the close. On 12-02 the last names came between
  03:31 and 05:15 ET (model 1's prompt). An evening run would see an incomplete session.
- Yahoo's newest daily bar is not reliable until the next morning.
- The evening already holds model 1's 16:47 run and the 17:23 grading, the busiest stretch in the session.
- At 07:31 both sources are final for T-1, so the am run does the refresh, the resolution and the scoring in one
  place. Scores are not urgent.

**Why not D2's 06:40 disk-only am run.** At 06:40 the am would wait behind model 1's 06:12 turn and then sit in front
of model 1's retry. It would also need an evening and a 05:35 Yahoo refresh. At 07:31 the am can refresh Yahoo and call
RH itself, and it still lands about 100 minutes before its 09:25 deadline.

### 1.3 Robinhood calls per run

Symbol lists come from the run's universe snapshot in a fixed order: funds by (group, pair_id, ticker), underlyings
and proxies by symbol. `fyctl.py <kind> start` generates the calls and prints them as JSON; the agent copies them.

**The am run** (about 12 calls in one message):

| k | Tool | Input | Calls |
|---|---|---|---|
| HF1.. | `get_equity_historicals` | funds, at most 75 per call; `interval` "day", `adjustment_type` "split", `bounds` "regular", `start_time` S, `end_time` T | 2 for D2's 129 funds, 4 for D1's 260 |
| HU1.. | `get_equity_historicals` | underlyings and proxies (stocks and ETFs only), at most 75; `adjustment_type` "all"; same window | 1-2 |
| IX | `get_index_historicals` | `instrument_ids` [VIX]; `interval` "day"; `start_time` T minus 100 calendar days; `end_time` T | 1 |
| E1-E3 | `get_earnings_calendar` | the single-stock underlyings and the top constituents of the AI-heavy index funds (D2 4.6); `start_date` T, T+31, T+62; `days` 31 | 3 |
| FU1.. | `get_equity_fundamentals` | funds, at most 100 per call (D2's dividend fields) | 2-3 |

- **The window start S** is the earlier of 25 sessions before T (the overlap with the Yahoo history, section 1.7)
  and one session before the entry of the oldest unresolved scored row. So every open row's window comes from one
  call on one adjustment basis. S is never more than 100 sessions before T; older rows resolve from Yahoo alone,
  flagged.
- **`end_time` = T as a date.** The tool rounds `end_time` down to 00:00Z, so the last bar is T-1's. The current
  day's bar is never returned before it closes.
- **Size.** With 63-session holds the window is about 65-90 sessions: 75 symbols x 90 bars is about 6,750 bars, about
  1.3 MB of JSON per call. The harness saves results that large to a file (section 1.4), so they cost the session's
  context only a one-line notice.

**The pm run** (about 5 calls in one message):

| k | Tool | Input | Calls |
|---|---|---|---|
| Q1.. | `get_equity_quotes` | funds, then proxies, at most 75 per call | 3-5 |
| IQ | `get_index_quotes` | `symbols` ["VIX", "SPX", "NDX"] | 1 |
| (am calls) | as above | only if the am's state snapshot is missing | 0 or about 12 |

- **Batches of 75, not 20.** RH omits the close block above 20 symbols, but the quote block still carries
  `previous_close`, `previous_close_date` and `adjusted_previous_close`, which is all the pm needs (D2 2.3). The
  official settled close comes later anyway, from the resolver's settled bars. The builders confirm once, outside
  the production windows, that 75 symbols per quote call are accepted; the fallback is 20 per call.
- **Context.** About 230 quotes return inline, roughly 170 KB or 45k tokens per pm run. If the quote tool accepts 120
  or more symbols per call, two calls whose results exceed the harness's inline limit (about 100,000 characters) are
  saved to files instead and keep that out of the session's context. The parser handles both envelopes.
- **Earnings and fundamentals at the pm.** They come from the am's snapshot. Adding the three calendar calls to the
  pm message would cost about 2 seconds, if the orchestrator prefers a same-day calendar (section 8).

**Speed.** The calls of a run go in one message. In this session's stored transcripts, RH tool latency had a median of
0.2-0.4 s (90th percentile at most 0.6 s). Calls made in one message cost about 0.6 s each end to end; calls made one
by one cost about 5 s each (90th percentile 8-12 s).

**Never called.** Any order, review, approval, account, position, portfolio or option tool. The plan uses an allowlist
of seven read tools (the six above and `get_indexes`). If the run's stretch of the transcript holds any other
Robinhood call, `finish` stops and tells the owner (section 1.4, step 9).

### 1.4 Reading the results from the transcript (no retyping)

This is the rh_bars.py and earnings_pit.py pattern, generalised with a plan.

1. **Plan.** `start` writes data/raw/letf/live/runs/`<run_id>`/plan.json: run_id, created_utc and the calls
   ({k, tool, input, purpose, required}). Inputs are canonical JSON (sorted keys; symbols in the plan's order). It
   prints `{"status": "go", "run_id": ..., "calls": [...]}`.
2. **Calls.** The agent loads the tools' schemas with ToolSearch (the RH server requires it) and makes every call in
   one message, copying each input.
3. **Transcript.** `finish --transcript <path>` reads the session transcript (the path model 1's prompts name), plus
   every *.jsonl in the project folder and in its subagents folders modified after created_utc: a compaction or a
   subagent can put the calls in another file. It pairs each tool_use (name, input, id, timestamp) with its
   tool_result (tool_use_id, content, is_error, timestamp). Only records after created_utc count.
4. **Decoding.** The content is a string or a list of text parts.
   - If the text is the harness's notice ("... exceeds maximum allowed tokens. Output has been saved to `<path>`";
     is_error is false in that case), the saved file is read. It is a JSON array of content parts; their texts are
     joined and parsed.
   - Otherwise the text is parsed as JSON.
   - fy has its own decoder. A test checks that it agrees with earnings_pit._results on every fixture. fy does not
     import model 1's locked code for this.
5. **Matching.** A transcript call matches plan call k when the tool names are equal and the canonical inputs are
   equal.
   - The same symbols in another order: matched, with a warning.
   - Any other difference (a symbol missing, another window or adjustment): not matched; listed under `mismatched`
     with the difference.
   - The latest successful attempt for k wins. Failed attempts (is_error true, an `error` key, unparsable text) are
     listed under `failed`.
6. **Validation, per tool.**
   - Historicals: the results' symbols are a subset of those requested (an extra symbol is an error); interval
     "day" and bounds "regular"; bars sorted, `begins_at` at 00:00:00Z and inside [start, end); prices parse as
     positive decimals; session "reg". Interpolated bars are kept in the saved file and never used. Requested
     symbols without a result are listed as `no_data`.
   - Quotes: one result per requested symbol; `last_trade_price`, bid, ask, `previous_close` and
     `adjusted_previous_close` parse; `previous_close_date` is the session before T (else flag `prev_close_date`);
     venue times parse; `has_traded` is a boolean; the close block is optional.
   - Index quotes: VIX, SPX and NDX each with a value and a time. A `restricted` entry is listed.
   - Index historicals: day bars, as above.
   - Earnings calendar: entries for requested symbols only; `report.date` parses; `timing` is am, pm or empty;
     `next_start_date` is recorded.
   - Fundamentals: one entry per requested symbol.
7. **Saving.** data/raw/letf/live/rh/`<T>`/`<run_id>`/`<k>_<tool>`.json holds {tool, k, input, tool_use_id,
   requested_utc, fetched_utc, transcript, result_sha256 (of the exact result text), data (the parsed result,
   verbatim)}.
   - A file is never overwritten. The same tool_use_id is a no-op. A newer successful attempt is written as
     `<k>_<tool>_r<fetched>`.json, and the save report names the one used.
   - Each write appends a line to data/raw/letf/live/rh/MANIFEST.jsonl: file, sha256, run_id, k, tool_use_id,
     fetched_utc.
8. **Report.** JSON with saved, missing (required calls without a good result), failed, mismatched, no_data and
   warnings. If a required call is missing, `finish` exits with code 3 and a `retry` list holding the planned inputs.
   The agent makes those calls once more and runs `finish` again.
9. **Safety.** A call of any Robinhood tool outside the allowlist in the run's stretch of the transcript stops the
   run with code 20. It cannot happen if the prompt is followed; the check makes it visible if it does.

**Why a plan.** The agent types no result, and even the inputs it types are checked against what the code asked for.
The parse happens in the same turn as the calls because the transcript is not ours to keep: on 2026-12-18 at 07:34
UTC this session's main transcript held only its last three hours of records, and the saved-file folder is the
harness's.

### 1.5 The raw layout

```
data/raw/letf/                         git-ignored; on this container's disk only
  bars/<SYMBOL>.parquet                long history (Yahoo), refreshed by the am run and weekly
  rates.parquet, vix.parquet           refreshed by the am run
  manifest.json                        per file: rows, first, last, bytes, sha256
  attic/<YYYY-MM-DD>/<file>            a file as it was before a refresh replaced it; never deleted
  live/
    rh/<T>/<run_id>/<k>_<tool>.json    verbatim Robinhood results (and _r<fetched> attempts)
    rh/MANIFEST.jsonl
    yahoo/<T>/<run_id>/intraday.json   pm VIX3M and VXN reads, fallback quotes
    yahoo/refresh_log.jsonl            one line per refresh: appended, re-downloaded, quarantined, failed
    yahoo/quarantine/<SYMBOL>_<T>.parquet
    runs/<run_id>/plan.json            the calls
    runs/<run_id>/state.json           the phase record and the lease
    runs/<run_id>/save_report.json
    runs/<run_id>/state_snapshot.json  the state handed to the forecaster
    runs/<run_id>/staging/             files before sealing
    runs/<run_id>/grid_full.csv.gz     the full-precision grid
    outcomes/outcomes.parquet          closed outcome store: resolve.py writes, score.py reads
    outcomes/rows_scored.parquet       closed per-row scores
    quarantine/                        sealed-file conflicts
    fy_run.lock                        the flock file
```

- **Retention.** RH saves are about 10 MB a day, mostly the six large historicals results. The weekly run gzips
  files older than 30 days in place and keeps their pre-compression sha256 in the manifest: about 0.6 GB a year.
- **Never committed.** Nothing under data/raw is committed (.gitignore; vendor terms).
- **If the disk is lost.** Model 1 stops on its own check, and the fy runs stop and tell the owner (section 5.9).
  Every forecast is in git. The data set is rebuilt with `letf_data.py all` outside the production windows. The closed
  outcome store is rebuilt by resolving again from fresh downloads: RH serves up to 5,000 day bars per symbol (about
  19 years), and Yahoo the full history.

### 1.6 Yahoo: the long history and the fallback

**Who calls Yahoo, and when.**
- The am run (07:31 or later): the incremental refresh.
- The pm run: two symbols (^VIX3M, ^VXN) intraday, and fallback prices if RH fails.
- The weekly run: the full refresh.
- Never in 06:00-07:20 or 16:40-17:50 (model 1). The refresh code checks the clock before every batch and stops, not
  fails, inside a window. Tests inject the clock.

**letf_data.YAHOO_BLACKOUT.** It also holds 14:45-15:45 and 18:20-18:55, the windows of the edge runs that A13
closed. They protect nothing now, and the first one would block the pm's VIX3M and VXN read. Decision: reduce it to
model 1's two windows and note the change in LETF_DATA.md. Until then the pm run uses the previous closes for VIX3M and
VXN (flags `vix3m_prev_close`, `vxn_prev_close`; D2 2.3).

**The incremental refresh (am).**
- **Symbols.** Every fund in the current universe snapshot; closing funds while they still have open rows; every
  underlying and proxy; ^VIX, ^VIX3M, ^VXN, ^IRX; and FRED DTB3 for rates.
- **Request.** `yf.download(batch, start=<stored last date minus 10 sessions>, auto_adjust=False, actions=True,
  group_by="ticker", threads=True, timeout=30)`, in batches of 40, then 8, then 1 for failures (letf_data.download's
  pattern and its 4-second pauses).
- **Per symbol, the overlap (up to 10 sessions) against the stored rows:**
  1. Closes equal within 1e-6 (relative) and no split in the new rows: append the new rows (atomic parquet replace,
     manifest updated).
  2. Every overlap close off by one common factor (within 1e-4), or a split in the new rows: the stored history is
     on an old split basis. Download the full history (period "max"). Check that its returns agree with the stored
     returns on the common range (within 1e-6, except rows listed in letf_bar_issues.csv). Move the old file to the
     attic and replace it.
  3. Any other difference (a revised bar): keep the stored file, put the new rows in quarantine, flag
     `yahoo_revision`. The weekly run reviews it.
- **Dividends need no download.** OHLC are split-adjusted, not dividend-adjusted. The state computes total returns
  as (close + dividend) / previous close - 1 from the close and dividend columns. It never uses adj_close, whose whole
  history moves with each dividend.
- **Budget.** 5 minutes. Symbols not refreshed by then keep their stored end; the state takes the missing sessions
  from RH (flag `yahoo_stale`).
- **New, closed and reused tickers.** A new fund (in the snapshot, no file) gets a full download. A closed fund is no
  longer requested; its file is kept. A downloaded history that starts after the stored last date, or whose start
  differs from the inception in letf_universe.csv, is not merged (flag `ticker_reuse`).

**The weekly full refresh** (Saturday). Period "max" for every symbol; case 2's comparison for every file; the attic
for every replaced file; manifest.json rebuilt. A QA file lists new splits, new distributions, revisions, quarantines
and failures: outputs/fy/ops/`<date>`_weekly.json.

**Yahoo as the fallback.**
- **am.** A fund or underlying without an RH bar for T-1 (not yet published, halted, or the call failed) takes
  Yahoo's T-1 bar from the morning refresh (flag `src_yahoo_last`).
- **pm.** If RH quotes fail, Yahoo intraday prices (one-minute bars of the day, the last bar's close and time;
  `px_ref_src` = `yahoo_quote`). If Yahoo fails too, the previous closes, and the message says "no live quotes" (D2
  2.3).
- **Resolution.** If RH has no bar for a session after two final sessions (livecal.FALLBACK_SESSIONS), Yahoo's bar
  counts. This is model 1's rule.

### 1.7 Merging the long history with the live bars

**The principle.** Returns are spliced; levels are never mixed across sources; nothing from RH is ever written into
data/raw/letf/bars. The merged series exists only in memory, inside the state read.

**Per symbol s at run T:**
1. Y is Yahoo's rows (open, high, low, close, dividend, split) through d_Y. R is the RH bars from this run's call
   (funds `split`, underlyings `all`), real bars only, through d_R.
2. **Overlap check** on the sessions in both. Returns must agree within 2e-4 on at least 90% of the overlap and on its
   last 3 sessions: funds compare Yahoo close returns with RH `split` returns; underlyings compare Yahoo total returns
   with RH `all` returns. Otherwise flag `source_conflict` and use RH for the overlap. RH is the consolidated tape the
   owner's broker reports, and Yahoo's LETF bars have had unexplained level shifts this month (LITZ 2026-12-11, LRCU
   2026-12-14; LETF_DATA).
3. **The splice point** is the last session in both sources that agrees. Returns after it come from RH, each computed
   from RH's own previous close (the call starts at least 25 sessions back). Gaps (open over previous close) and
   intraday moves (close over open) also come from one source per session.
4. **Missing T-1.** If d_R is before T-1 and d_Y reaches T-1, Yahoo supplies the missing sessions (flag
   `src_yahoo_last`). If neither reaches T-1, the state ends at the later of the two and the row is flagged
   `state_stale` (D2 3.8).
5. **Levels.** The merged returns are anchored at the latest close of the source that supplied the last session, on
   today's split basis.

**Splits and reverse splits.**
- **Detection, three ways.**
  - Yahoo's split column.
  - RH `split` bars of the overlap that differ from the previous run's saved bars by one common factor.
  - At the pm, the ratio `adjusted_previous_close` / `previous_close`. Outside [0.8, 1.25] it is a split. Inside
    that range and not 1, it is a distribution going ex today (flag `exdiv_today`).
- **The identity check.** On any session in the window, |fund return - L x underlying return| above 0.25 with no
  split on record is flagged `suspect_jump`. That fund gets no forecast and is reported. A 1-for-10 reverse split left
  unadjusted shows as +900%; normal tracking differences are far below 1%. The check compares two returns of one
  session; it is a data check, not a return statistic.
- **Resolution** reads one RH call that spans the row's whole window, so a split inside the window is already on one
  basis. Yahoo bars are used only after section 1.6's rebasing check.
- **The pm's move today** is `px_ref` / `adjusted_previous_close` - 1, which is right across a split that takes effect
  at today's open.

**Distributions.** Yahoo's dividend column for funds and underlyings; RH fundamentals' dividend fields as the
forward-looking source for funds (D2 4.6, with its staleness flag); the pm ratio above. The state read lists the
distributions inside its window. It computes no return from them beyond the state's own total-return series.

**New, closing, closed and halted funds.**
- **New.** The run universe is the weekly snapshot (D2 1.1, including at least 60 sessions of the fund's own bars). A
  fund that qualifies mid-week waits for the next build.
- **Closing.** Once a liquidation announcement is in the snapshot, the fund gets no new forecast. SDD and SKYU halt
  before the open on 2027-01-06. Open rows keep resolving; a halt before a row's exit makes the row void (D1 8.2).
- **Halted or missing.** No RH bar and no Yahoo bar for the latest session while other symbols have one: `halted` for
  that session. Three such sessions in a row: the fund leaves the runs until the weekly build, and the message says
  so. At the pm, a quote with no trade today and a last trade older than the previous close is `no_live_quote` (D2),
  and `halted` if the quote's state says so.
- **Ticker reuse.** Never merged (section 1.6).

**Publication lag.**
- RH publishes a session's day bars name by name for hours after the close. A bar is **settled** when the same call
  holds a later real bar for that symbol. Until then even its close may change: RH's own guide says the most recent
  bar's close is not the official settled close.
- The am state uses T-1's bar as published at 07:31: it is the best value available.
- The pm checks it against the quote's `previous_close`. If they differ by more than 0.05%, the pm uses the quote's
  value (flag `close_revised`).
- The resolver uses settled bars only, or Yahoo's after two final sessions (livecal.FALLBACK_SESSIONS).

**Holidays and half days** (research/live/livecal.py):
- Every command starts with `livecal.is_session(T)`. A non-session is a quiet stop (exit 10).
- Holds and windows count sessions with `livecal.sessions_after` and `sessions_between`. D1's half-day variance factor
  reads `livecal.is_half_day`.
- Deadlines come from `livecal.close_utc(T)` (13:00 on half days such as 2026-12-24 and 2027-11-26), never from fixed
  clock times (section 4.5).
- Unscheduled full-day closures: livecal reads config/live_closures.json (model 1's declarations). fy reads it and
  never writes it.
- livecal covers sessions through 2028-12-31. The weekly run warns 90 days before the end. Extending it is a model 1
  change, under model 1's lock procedure.

### 1.8 VIX, VIX3M, VXN and rates

- **Daily.** Yahoo closes of ^VIX, ^VIX3M and ^VXN are appended to vix.parquet by the am refresh. The DEV reference
  values and the selloff rule use the same source. RH's VIX day bars are the check: a difference above 0.05 points
  on a session is flagged `vix_conflict`, and the selloff rule keeps Yahoo's value unless letf_bar_issues.csv flags
  it.
- **Intraday (pm).** VIX, SPX and NDX from RH `get_index_quotes`. VIX3M and VXN from a Yahoo intraday read at about
  14:55 (two symbols, about 2 seconds).
- **Instrument ids** (from `get_indexes` on 2026-12-18): VIX 3b912aa2-88f9-4682-8ae3-e39520bdf4db, SPX
  432fbbb8-b82c-454a-852d-eb85382c7066, NDX 50c298f7-27a8-44a1-b049-ec153cf2892f. RUT is restricted ("Quotes for RUT
  aren't available through the MCP"). VIX3M and VXN are not listed. The ids live in research/fy/live/config.json. A
  failed index call triggers a `get_indexes` lookup and a warning.
- **Rates.** rates.parquet (FRED DTB3; Yahoo ^IRX after FRED's last day). The last value is used, flagged `rf_stale`
  if it is older than 5 sessions.

### 1.9 Earnings snapshots

- The am's three calendar results (starting at T, T+31 and T+62, 31 days each; symbols as in D2 4.6) are the run's
  snapshot.
- The state read uses the newest snapshot whose fetched_utc is before the run's information cutoff: the am uses its
  own; the pm uses the am's, or its own calls if the am failed. A snapshot more than 3 sessions old is flagged (D2
  4.6).
- A symbol absent from all three results has no report inside the 93 days. D2's estimate rule then applies
  (`earn_estimated`).
- D1's DEV earnings dates (Yahoo history and a heuristic) are a separate, DEV-only data set.

---

## 2. The forecast-only state read

### 2.1 The module and who may import it

- **research/fy/live/state_read.py** is the only code that reads post-2018 market data for a forecast. It reads raw
  files directly. It never imports letf_data's guarded loaders (`load_bars`, `load_synth`, `load_rates`, `load_vix`,
  `universe`) and never calls `guard.check_window`, whose signature and meaning stay as they are.
- **Importers:** research/fy/live/run.py, and universe_build.py for D2's weekly build (it needs current dollar
  volumes). Nothing else.
- **research/fy/code stays the DEV tree.** Nothing in it imports anything from research/fy/live. D1's model code is
  pure: it takes the state as arguments and reads no file.

### 2.2 Exactly what it reads

| Purpose | Files | Rows (cap) | Columns | Used for |
|---|---|---|---|---|
| `universe` | the weekly snapshot outputs/fy/universe/`<date>`.csv; research/fy/results/letf_universe.csv and letf_costs.csv | all | ticker, L, underlying, proxy, group, pair, costs, status, inception | which funds; L and c |
| `u_filter` | data/raw/letf/bars/`<U>`.parquet, each underlying and proxy | the last 1,260 sessions before T | date, open, close, dividend, split | D1's filter end state (h, q) and the comparator's volatility |
| `u_context` | the same rows | inside the 1,260 | close | close over SMA50 and SMA200, drawdown from the 252-session high, rv21 (D2 3.7) |
| `f_state` | data/raw/letf/bars/`<F>`.parquet, each fund | the last 63 sessions | date, close, volume, dividend, split | last close, median 60-session dollar volume, splits and distributions in the window, identity check |
| `rates` | data/raw/letf/rates.parquet | the last 10 rows | rate | financing |
| `vix` | data/raw/letf/vix.parquet | the last 60 rows | vix, vix3m, vxn | header, selloff state |
| `rh_hist` | data/raw/letf/live/rh/`<T>`/`<run>`/*historicals*.json | the call's window (at most 100 sessions) | OHLCV | splice, latest sessions |
| `rh_quotes` | .../*equity_quotes*.json | today | quote block | `px_ref`, the move today |
| `rh_index` | .../*index_quotes*.json, *index_historicals*.json | today; at most 100 days | value | VIX intraday; check |
| `earnings` | .../*earnings_calendar*.json | three 31-day windows | report date, timing, verified | cuts |
| `fundamentals` | .../*fundamentals*.json | today | dividend fields | distributions |
| `yahoo_intraday` | data/raw/letf/live/yahoo/`<T>`/`<run>`/intraday.json | today | price, time | VIX3M, VXN; fallback prices |
| `am_state` (pm only) | data/raw/letf/live/runs/`<T>_am`/state_snapshot.json | | the am's state | the pm's base |
| `model1` | outputs/live/forecast_`<T>`.json | | the fields D2 3.7 lists | header context |

- **Caps** are constants in state_read.py, also recorded in the parameter file. A request beyond a cap raises; it
  never truncates silently.
- **1,260 sessions** is D1's filter window (D1 1.9). D2's 300-session cap would cut D1's filter start (section 8).
- **No network.** The state read only reads what the saver and the refresh wrote to disk.

### 2.3 What it may compute, and what it may not

**It returns only scalars per symbol, and the earnings list:**
- **Underlying:** h and q (D1's filter end state); the comparator's volatility; the last close and its date; the
  provisional move today (pm); the number of sessions read; and the context numbers close over SMA50 and SMA200,
  drawdown from the 252-session high and rv21. Rule (3) names these: "latest prices, filtered volatility, trend,
  drawdown, earnings dates".
- **Fund:** the last close and its date; median 60-session dollar volume; the splits and distributions in its window
  (date, ratio or amount); the identity-check flags; `px_ref` and its source (pm).
- **Market:** rf and its date; VIX, VIX3M and VXN with their dates; VIX over its prior-50 mean.
- **Earnings:** the next report date and timing per underlying, and the snapshot id.

**It may not compute or return:**
- any return of a fund, an underlying or a rule over a period, other than the one-session provisional move;
- any hit rate, P&L, equity curve, growth or Sharpe ratio;
- any series of returns.

The filter consumes returns internally; the function returns its end state only.

### 2.4 The log

research/fy/results/live_state_reads.jsonl is append-only, with one line per read call. A read call reads one
purpose's files for one run:

```json
{"utc": "2026-12-21T19:54:03Z", "run_id": "2026-12-21_pm", "reader": "fy.state_read",
 "code_sha": "<git blob sha8 of state_read.py>", "purpose": "u_filter", "cap_sessions": 1260,
 "files": [["data/raw/letf/bars/QQQ.parquet", "2021-12-08", "2026-12-18", 1260, "3f9a01c2"]]}
```

- Each file entry holds the path, the first and last date read, the rows and the file's sha8.
- The line is written before the data are used: one write with O_APPEND under a flock on the log, then fsync.
- About 15 lines and 30 KB a run, mostly the `u_filter` list: about 15 MB a year before git's compression. The log is
  committed with each run's outputs.
- The run manifest records the line range the run appended.

### 2.5 The outcome read: the second declared path

Scoring needs outcomes: did the take-profit fill first? research/fy/live/resolve.py:
- **reads** only fund bars dated from the entry session of a due row through its last possible exit, and only dates
  after 2026-11-27 (LIVE): the latest am call that spans the row's window, and Yahoo's rows in
  data/raw/letf/bars/`<F>`.parquet;
- **logs** every read to research/fy/results/live_resolution_reads.jsonl (same schema, purpose `resolve`);
- **writes** per-row outcomes to data/raw/letf/live/outcomes/outcomes.parquet: a closed, git-ignored store with
  forecast_id, category, exit session, realized return, entry close, sources and flags;
- **is imported only by** score.py. score.py reads the store only through the declared proper-score functions (log
  score and Brier, plus D1's secondary scores) and writes only the whitelisted per-run columns of letf_scores.csv
  (section 3.5) and the closed per-row score store.

No code aggregates outcomes or realized returns by exit rule, fund, group or period: no hit rate, no mean trade
return, no equity curve (D1 8.2). No message quotes an outcome.

This is D1's open item 1. **The orchestrator confirms this reading of rule (1) before the first live score is
written.** Until then resolve.py and score.py are built and tested on synthetic data only.

### 2.6 The tests that prove it

1. **Guard tripwire (end to end).** A test runs `am start`, `am finish`, `pm start`, `pm finish`, the resolver and the
   scorer on a synthetic world in a temporary directory: raw files dated through 2027-03 and fixture transcripts.
   - Before the run it wraps `guard.check_window`, `guard.window_allowed` and each guarded loader of letf_data
     (`load_bars`, `load_synth`, `load_rates`, `load_vix`, `universe`) in recorders that then call the originals.
   - After the run it asserts: no recorded call has an end date after DEV_END; none passed `live_forward=True`;
     holdout_reads.log was neither created nor grown; FINALISTS.json does not exist and was never created.
   - The parameter file is a fixture; no DEV fit runs in this test.
2. **Import graph.** The AST of every .py under research/fy is checked:
   - state_read is imported only by run.py and universe_build.py;
   - resolve is imported only by score.py;
   - nothing under research/fy/code imports from research/fy/live;
   - state_read.py and resolve.py import nothing from letf_data except an explicit allowlist of names (path
     constants, BAR_COLS).
3. **Raw-read lint.** Outside state_read.py, resolve.py, rh_save.py and yahoo_refresh.py, no module under
   research/fy/live calls read_parquet, read_csv, read_json or open() on a path under data/raw or outputs/live. The AST
   checks call targets and string literals; the few named exceptions are listed in the test.
4. **Caps.** A request one session beyond each cap raises. A fixture with 2,000 sessions yields exactly 1,260 rows read,
   and the log line says so.
5. **One log line per read call.** The lines appended equal the read calls made. Each line names every file read, with
   the first and last dates of the rows actually read (checked against the fixture).
6. **Output whitelist.**
   - The dict state_read returns has exactly the listed keys, with scalar values (no arrays or Series beyond the
     earnings list).
   - Run files, manifests, letf_forecasts.csv and letf_scores.csv have exactly their declared columns.
   - No committed column name contains a forbidden fragment: pnl, cagr, sharpe, hit_rate, win, equity, cum_ret, perf,
     realized.
7. **Canary.** The test plants distinctive returns in the synthetic world.
   - It computes, on that synthetic data only, each fund's and each underlying's 21-, 63- and 252-session return
     before T, and the result of every exit spec applied to every past entry date in the fixture. It rounds each to
     4, 5 and 6 decimals.
   - After the run it scans every committed file and the message for those numbers. None may appear.
   - Drawdown and rv21 are allowed state and are not canaries.
8. **No look-ahead.** Changing any fixture bar dated after the run's information cutoff (am: T-1's close; pm: the
   latest quote time) leaves every forecast bit-identical. Changing a bar before the cutoff changes the state.
9. **check_window unchanged.** `inspect.signature(guard.check_window)` equals the signature recorded in the test, and
   DEV_END and HO_END equal 2018-12-31 and 2026-11-27.
10. **Resolver dates.** resolve.py raises on a read of any date on or before 2026-11-27 or before a row's entry
    session, and on any row whose window is not yet due.

### 2.7 The data set's identity after refreshes

The daily refresh changes data/raw/letf/bars, so the sha256 of its files and of manifest.json change. D1's frozen
parameter file records those hashes (D1 1.10). Two measures keep the freeze checkable:
- **The attic** keeps every replaced file, so the exact files of the freeze can be restored.
- **A DEV-slice hash (recommended to D1).** Record per input file the sha256 of a canonical CSV of (date, total
  return rounded to 1e-10, gap, intraday return) for rows on or before 2018-12-31, next to the file hash. Appends after
  2018 and split rebasing leave it unchanged. A Yahoo revision of a DEV row changes it, which is exactly what should
  be caught. The weekly run recomputes these hashes through the guarded loaders (DEV dates only) and reports any
  change.

---

## 3. Files, logs and failures

### 3.1 Layout

Committed:

```
outputs/fy/
  runs/<T>_am.csv, <T>_am.run.json, <T>_am.msg.txt
  runs/<T>_pm.csv, <T>_pm.grid.csv.gz, <T>_pm.run.json, <T>_pm.msg.txt
  runs/<T>_pm_r1.*          a rerun (D2 2.5)
  letf_forecasts.csv        append-only: every scored forecast, one row each
  letf_scores.csv           append-only: one row per run and score scope, written when complete
  promotion.json            the promotion state the hook reads; rewritten only at a look
  ledger.jsonl              append-only, hash-chained: one line per sealed run
  market_log.csv            append-only: D2's market header, one row per run
  ops_log.csv               append-only: one row per run attempt (phases, times, exit code, pushed_utc)
  universe/<date>.csv       the weekly snapshot (D2 section 1)
  ops/<date>_weekly.json    the weekly data QA
research/fy/results/live_state_reads.jsonl, live_resolution_reads.jsonl   append-only read logs
```

Not committed: everything under data/raw (section 1.5).

### 3.2 The run file and its companions

- **`<T>_<kind>.csv`.** D2's wide file (D2 3.4, 3.5): one row per fund in the run's universe for the headline exit,
  the model next to the comparator, `model_version`, `param_hash` and `cmp_version` on every row, flags. D3 adds no
  column; `forecast_id` is derived (section 3.4).
- **`<T>_pm.grid.csv.gz`.** The grid companion, D2 3.6 or D1 4.3 as reconciled. Probabilities are rounded to 4
  decimals and returns to 5. Budget: 400 KB a run (section 3.10). The full-precision grid stays in
  data/raw/letf/live/runs/`<run>`/grid_full.csv.gz, with its sha256 in the manifest.
- **`<T>_<kind>.msg.txt`.** The message as sent (D2 section 5). It carries the first 8 hex of the wide file's sha256
  and of the block appended to letf_forecasts.csv.

### 3.3 The manifest (`<T>_<kind>.run.json`)

- **Identity:** run_id, kind, entry session, half day, close_utc, the deadlines (land target, no start, nothing
  written), rerun_of and its reason.
- **Timings:** created_utc; the start and end of each phase (check, plan, calls (from the transcript: first request
  to last result), save, Yahoo, state, forecast per engine, write, seal, commit, push), in seconds; the degrade steps
  taken.
- **Code:** git commit and `dirty: false` (the run refuses otherwise); the sha256 of every imported module under
  research/fy (from sys.modules); Python and package versions (numpy, pandas, scipy, pyarrow, yfinance).
- **Model:** model_version, the parameter file's full sha256, cmp_version, N per underlying, the worker count, the
  seed rule.
- **Inputs:**
  - every file read: path, sha256, first and last date, rows (the same entries as the read-log lines, whose line range
    is recorded);
  - every RH save: k, tool, tool_use_id, fetched_utc, sha256, symbols requested, returned and without data;
  - the Yahoo refresh: symbols appended, downloaded in full, quarantined, failed.
- **Universe:** the snapshot file and its sha256; counts planned, forecast and skipped, by group; each skipped fund
  with its reason.
- **State snapshot:** per underlying, the state the forecaster received (D1 1.9), so any row can be recomputed.
- **Market header** (D2 3.7).
- **Outputs:** each file with rows, bytes and sha256; the first and last forecast_id appended to the forecast log and
  the sha256 of the appended block.
- **Warnings and errors:** lists of {code, detail}.
- **Hygiene:** the line range in live_state_reads.jsonl; the guard self-check result; `finalists_absent: true`.

### 3.4 The forecast log, outputs/fy/letf_forecasts.csv

- **Rows.** One row per forecast in the scored set S of a sealed run, am and pm both. D2 2.4 decides which count for
  what.
- **S is declared in the parameter file** (D1 1.10), never in code or per run: at least D2's headline X1 for pair
  leaders, plus whatever exits the reconciled pre-registration scores.
- **Budget.** At most 2,000 rows a run. If the reconciled S is larger (D1's 8,000 representative-fund rows), the log
  becomes immutable per-run shards, outputs/fy/log/`<run>`.csv.gz with these columns, and letf_forecasts.csv keeps
  one row per shard (run_id, rows, sha256).
- **Columns, in order:** `forecast_id` (`<run_id>:<ticker>:<exit_id>`), `run_id`, `kind`, `entry_session`,
  `sealed_utc`, `ticker`, `pair_id`, `pair_rank`, `underlying`, `L`, `exit_id`, `tp`, `stop`, `max_hold`, `hold_eff`,
  `earn_cut`, `px_ref`, `px_ref_src`, `p_tp_m`, `p_stop_m`, `p_time_m`, `p_tp_c`, `p_stop_c`, `p_time_c` (and the
  C1 columns if C1 is kept), `e_xlr_m`, `e_xlr_c`, `r_q05_m`, `r_q50_m`, `r_q95_m`, `informative`, `model_version`,
  `param_hash`, `cmp_version`, `run_file_sha8`, `supersedes`, `flags`.
- **Probabilities** have 6 decimals, after D1 8.1's floor and renormalisation, so the logged numbers are the scored
  numbers. `informative` uses forecasts only (D1 8.1).
- **Append-only, enforced.** Seal rewrites the file atomically as the old bytes plus the new rows, after checking that
  the file's sha256 equals the `log_sha256_after` of the last ledger line. Any difference stops the run and tells the
  owner: it means tampering or a second writer.
- **Ids.** An id already present is skipped if the row is identical and refused if it differs.
- **Corrections.** A rerun's rows have new ids (`<run_id>_r1:...`) and `supersedes` naming the old id. The scorer
  uses the latest row sealed before the run's deadline (D2 2.5). Nothing is deleted or edited.
- **Size.** About 300 bytes a row. 200 rows a day (D2's S, am and pm) is about 15 MB of text a year, appended, which
  git compresses well.

### 3.5 The score file, outputs/fy/letf_scores.csv, and promotion.json

- **When.** score.py writes in the am run, once every row of a run is resolved or void: one row per (run_id, scope).
  Scopes: `primary` (D1 8.1's log score or D2's three-way log score, as reconciled), `brier`, and the declared
  secondary scores.
- **Columns:** `score_id`, `run_id`, `kind`, `entry_session`, `record` (1 if the run is the record for its entry
  session, D2 2.4), `fallback_am`, `scope`, `n_logged`, `n_scored`, `n_void`, `n_informative`, `n_pairs`,
  `model_mean`, `comp_mean`, `d_run` (model minus comparator, D1's pair weighting), `c1_mean`, `d_run_c1`,
  `resolved_through`, `sources` (rh, rh+yahoo, yahoo), `n_bar_conflict`, `n_ambiguous`, `n_split_in_window`,
  `n_distribution_in_window`, `selloff_day` (official VIX rule, D1 8.3), `episode_id`, `cluster_id`, `cluster_first`,
  `eligible`, `ineligible_reason`, `model_version`, `scorer_version`, `written_utc`, `supersedes`.
- **Left out on purpose:** outcome category counts, realized returns, and any per-fund or per-exit breakdown.
- **Eligibility.** The run's files were sealed before its nothing-written deadline, and pushed before the outcome
  window opened: pm rows before T's close; am rows before T's open (D2 3.9). `pushed_utc` comes from ops_log.csv (the
  time the push succeeded) and is corroborated by the message's own timestamp and hash prefix.
- **Corrections.** A bar revision or a void found later appends a row with `supersedes`. Promotion uses the latest
  row that is not superseded.
- **promotion.json** is rewritten only when a look is reached (the cluster counts are fixed in advance, D1 8.4). It
  records the look, n, the mean of d, t, t without the most influential cluster, the decision, and the score_ids used.
  Between looks it holds only counts: clusters complete and the next look.
- **No running statistic.** No running mean or t is computed, written or messaged before a look. This is model 1's
  never-aggregate discipline (section 8).

### 3.6 Atomic writes and sealing

1. **Forecast** writes every output into data/raw/letf/live/runs/`<run_id>`/staging/, on the same filesystem as the
   repository: a temporary file, flush, fsync, `os.replace` to its staged name. A staged manifest then lists each
   file's sha256.
2. **Seal:**
   - (a) re-hash the staged files against the staged manifest;
   - (b) `os.replace` each into outputs/fy/runs/ (each move is atomic);
   - (c) append the forecast-log rows and the market-log row by the verified-prefix rewrite;
   - (d) append the ledger line `{"run_id", "sealed_utc", "files": {name: sha256}, "log_rows": [first_id, last_id],
     "log_sha256_after", "prev": <sha256 of the previous ledger line>}`. **This line is the commit point.**
   - (e) append the ops_log row.
3. **Publish:** commit and push (section 5.3).

A sealed file is never edited.

**Recovery** runs at the start of every command:
- Files in outputs/fy/runs for a run without a ledger line: if their sha256 match the staged manifest, seal resumes at
  (c); the appends are idempotent by forecast_id. Otherwise the files move to data/raw/letf/live/quarantine/, and the
  run stops and tells the owner.
- A ledger line whose files are missing: stop and tell. A sealed file is never re-created silently.

### 3.7 Idempotent reruns

- Every command is idempotent for its run_id. state.json records the phases done and their outputs' hashes; a phase
  already done is verified and skipped.
- Running a sealed run again without `--rerun` prints "already sealed" and exits 0, so a retry in the prompt cannot
  duplicate anything.
- `--rerun <reason>` is allowed only before the deadline and only after a transient failure (D2 2.5). It creates
  `<run_id>_r<n>` with its own plan and calls. Its forecasts get new ids with `supersedes`. The first sealed version
  stays in the log and in git.
- Calls repeated by mistake are harmless: the saver keeps the latest successful attempt and lists the others.

### 3.8 The run lock and the lease

- **The lock.** Every command holds an exclusive, non-blocking `fcntl.flock` on data/raw/letf/live/fy_run.lock for its
  whole duration, as cw_lock.run_lock does for CW. A second command fails at once with "locked by `<pid>`
  `<command>`". The kernel releases the lock if the process dies.
- **The lease.** Between commands, while the agent makes calls, the run holds a lease in its state.json: the owner
  run_id, the phase, and an expiry (start plus 40 minutes, renewed by each command). Another run's `start` refuses
  while a lease is live. After expiry it records "abandoned at phase P" and takes over.
- The lock file is under data/raw, so no commit can pick it up.

### 3.9 Partial failures

| Failure | What the run does | Message |
|---|---|---|
| Some RH calls fail | `finish` exits 3 with a retry list; one retry; then it goes on without them: missing symbols are flagged; am states use Yahoo; pm prices use Yahoo intraday | names what is missing |
| All RH calls fail | am: a Yahoo-only state (flag `no_rh`). pm: Yahoo intraday prices, else the previous closes ("no live quotes") | line 1 |
| The calls are not in the transcript | search the other transcripts; then treat them as failed | says so |
| A non-allowlisted RH tool in the run's stretch of the transcript | stop (code 20) | stop and tell |
| Yahoo refresh fails or times out | go on with the stored history plus RH (flag `yahoo_stale`) | a warning |
| Some underlyings fail in compute | their funds are written with `no_forecast` and the reason. The run seals if at least 80% of pair leaders have forecasts; otherwise it does not seal, and may rerun before the deadline | the count |
| A crash while writing or sealing | recovery (section 3.6) | if quarantined |
| The commit fails (index.lock or other) | 6 retries, 10 s apart; the lock file is never deleted. The files stay sealed but uncommitted; the next fy command commits them first | "sealed HH:MM, not committed" |
| The push fails | 4 retries (15, 30, 60, 120 s). Then committed but not pushed; the next run pushes. A non-fast-forward rejection stops the run | says so |
| A deadline is reached | nothing is written to outputs at or after it; a stub manifest goes to data/raw; an ops_log row | "pm not written: started HH:MM" |
| Data missing (bars, manifest, parameters) | stop | stop and tell |
| The hygiene self-check fails | stop | stop and tell |
| The message fails | the run is complete; the next message mentions it | |

A partly filled run before the deadline is better than none, but it is never padded: rows without a forecast are
written as such.

### 3.10 Size budget

- **Measured.** outputs/edge/runs holds 50 MB from 105 files after two weeks, and the repository's .git is 48 MB. The
  fy runs must not grow at that pace.
- **Per session:** two wide files (about 100 KB each), two manifests (about 100 KB each; the state snapshot and the
  input list are the bulk), the pm grid (at most 400 KB, already compressed), and about 60 KB of log lines. Text
  compresses about fourfold in git, so about 0.5 MB a session in the pack: roughly 100-120 MB a year.
- **Synthetic sizes measured here:** a 7,800 x 20 grid at 4 decimals is 0.37 MB gzipped; a 10,400 x 63 grid at 6
  significant digits is 2.33 MB, which is an upper bound since random values compress worst.
- **The weekly run reports growth.** If the pack grows faster than 120 MB a year, the declared fallback applies: the
  grid stays under data/raw with its sha256 in the committed manifest, and only the scored set is committed.

---

## 4. Time budget

### 4.1 Measurements (this container, 2026-12-18, synthetic data only)

**Compute.** The benchmark's model engine has a component GJR filter, filtered-historical-simulation draws of (gap,
intraday) pairs from an 8,000-pair pool, the daily-reset identity with financing and the zero floor, Brownian-bridge
take-profit touches, the exit rules with gap and same-session ordering, and the outputs (exit probabilities, E[R],
E[log], five quantiles, ruin, Kelly by tilting over 9 drifts). The comparator engine runs alongside on Gaussian draws.
Not in it: earnings draws, half days, D1's calibrated bridge, writing rows. Hence the fourfold allowance below.

| Grid | N | Funds on one underlying: 1 / 2 / 3 (single core, both engines) |
|---|---|---|
| D1: 40 exits, H 5 and 21 | 20,000 | 0.37 / 0.70 / 1.0 s |
| D1 | 40,000 | 0.67 / 1.33 / 1.94 s |
| D1 | 5,000 | 0.10 s per fund |
| D2: 60 specs, holds up to 63 | 20,000 | 0.91 / 1.80 / 2.57 s |
| D2 | 40,000 | 1.9 / 3.7 / 5.4 s |

**Parallel.** 40 underlyings with 2 funds each at N = 20,000: D1's grid took 25.3 s on 1 worker and 7.1 s on 4 (0.18 s
per underlying); D2's took 70.3 s and 19.1 s (0.48 s per underlying). The speed-up is 3.6 on 4 cores.

**I/O.**

| Operation | Time |
|---|---|
| reading 400 parquet files of 9,000 rows | 0.87 s |
| writing a 10,400 x 63 grid as csv.gz (6 significant digits) | 2.3 s (2.33 MB) |
| writing a 7,800 x 20 grid (4 decimals) | 0.41 s (0.37 MB) |
| scanning a 212 MB transcript for tool calls | 0.13 s |
| sha256 of 212 MB | 0.26 s |

**Agent and network** (from this session's transcripts): RH tool latency median 0.2-0.4 s (90th percentile at most
0.6 s). Calls in one message take about 0.6 s each; calls made one by one about 5 s each (90th percentile 8-12 s).
Each agent step (run a command, read its JSON, decide) takes about 5-10 s.

**What it means for a run.** At N = 20,000, single core, a fund costs about 0.35 s for D1's grid and 0.9 s for D2's.
D2's universe (129 funds) is then about 2 minutes on one core and 32 s on four; D1's (260 funds) about 90 s and 25
s. With the fourfold allowance: about 2 and 1.7 minutes on four workers, and about 4 minutes if a run carries both
grids.

### 4.2 The pm critical path

| Step | Typical | Bound used for planning |
|---|---|---|
| trigger to the first command (session idle) | 5-10 s | 30 s |
| `pm start`: checks, plan | 3 s | 10 s |
| load the tools' schemas (ToolSearch) | 5 s | 20 s |
| about 5 calls in one message | 5-10 s | 60 s (one retry) |
| `finish`: save | 2 s | 10 s |
| Yahoo VIX3M, VXN | 3 s | 20 s, then skipped |
| state (the am snapshot plus quotes) | 2 s | 20 s (40 s if the am failed) |
| forecast, both engines, N = 20,000, 4 workers | 0.5-1 min measured; 2-4 min with the allowance | 6 min |
| write and seal | 3 s | 15 s |
| commit, push | 5 s | 2 min (retries) |
| message | 10 s | 30 s |
| **total** | **about 3-5 min: lands about 14:56-14:58** | **about 11.6 min: lands about 15:05** |

A pm run that starts on time lands before 15:15 even at the planning bounds. The slack absorbs a late start: a pm
turn that starts by 15:03 still lands by 15:15 at the bounds. "Lands" means sealed, pushed and messaged.

**If the am failed**, the pm adds the am's data steps: the am's calls in the same message (about 10 s more), saving
the large results (5 s) and a Yahoo refresh capped at 3 minutes. It lands 3-5 minutes later.

### 4.3 Paths per fund

- **Decision:** N = 20,000 paths per engine and underlying (D1 1.8), in both runs, on 4 worker processes (one per
  core; nothing else heavy runs at 14:53-15:05).
- **Why not more.** N = 40,000 doubles the compute (measured): 4-8 minutes with the allowance, leaving no slack for a
  late start. At 20,000 the Monte Carlo error is at most 0.0036 on a probability, already small next to a score's
  outcome noise.
- **Why not less.** The am-minus-pm comparison and the scores want the same N in both runs, and 20,000 fits both.
- **The degrade ladder** (declared; each step is flagged in the manifest and in the rows):
  1. After the first 10% of underlyings the run projects its finish. If the projected seal time is after the land
     target minus 2 minutes (15:13; 12:13 on a half day), the remaining underlyings run at N = 10,000 (flag `n_10k`).
  2. If it is still projected after 15:20, the remaining underlyings compute only the scored set S and the headline
     (flag `grid_partial`).
  3. No compute starts after 15:35, and nothing is written at or after 15:50 (D2).

  The am run uses the same ladder against its own target, 08:15.
- **Before go-live** the builders time the real forecaster on the reconciled universe (test 6.8) and record the time
  per underlying in the parameter file. If the forecast takes more than 6 minutes at N = 20,000 on 4 workers, they
  come back to this section rather than lower N quietly.

### 4.4 The am run

| Step | Typical |
|---|---|
| start | 5 s |
| about 12 calls in one message | 10-20 s |
| save (six large saved-file results) | 5 s |
| Yahoo incremental refresh (about 400 symbols in batches of 40, 4 s pauses) | 1-3 min, capped at 5 |
| state (the full read) | 10-20 s |
| forecast | 2-4 min |
| seal, commit, push | 10 s |
| resolve, score, commit, push | 30-60 s |
| message | 10 s |
| **total** | **about 6-10 min: about 07:40 for a 07:31 start** |

The am starts no new phase after 08:25 except seal, publish and the message (resolution and scoring then wait for
the next am), so model 1's 08:38 backstop is never held
up by more than a few minutes.

### 4.5 Deadlines

| | Regular day | Half day (close 13:00) |
|---|---|---|
| am: trigger / no start after / no new phase after / nothing written after | 07:31 / 08:20 / 08:25 / 09:25 | the same |
| pm trigger | 14:53 (close - 67 min) | 11:53 (a one-shot task) |
| pm lands (target) | 15:15 (close - 45 min) | 12:15 |
| the owner's decision | 15:25 (close - 35 min) | 12:25 |
| pm: no start after | 15:35 (close - 25 min) | 12:35 |
| pm: nothing written at or after | 15:50 (close - 10 min) | 12:50 |

The pm times are computed from `livecal.close_utc(T)`, never hard-coded.

---

## 5. Scheduled tasks

### 5.1 One session, serialized turns

- **The fy tasks fire into the same persistent session as model 1's routines** (session_01XwDS4z25LHRJMm9UHZwq32).
  - data/raw (the data set, model 1's data, the fy raw saves) exists only on this container's disk.
  - The session's transcript path is fixed; model 1's prompts name it.
  - A due task waits until the running turn ends, so an fy run and a model 1 run never run at the same time.
- **Why not elsewhere.** A fresh session per run would have no data/raw, and it would push from another clone, which
  would make model 1's pushes non-fast-forward. A second persistent session pushing to the same branches has the same
  problem.
- **The cost.** A run waits behind any long turn (a workflow, interactive work). Three answers:
  - the operating rule: no long work in this session 07:25-08:20 and 14:40-15:20 ET on sessions (11:40-12:20 on half
    days);
  - each fy run reads the clock when it starts and applies its deadlines;
  - the watchdog (section 5.8) tells the owner when the pm file is not on the remote at 15:12.

### 5.2 Schedule

| Task | When (`CRON_TZ=America/New_York`) | Session | Steps |
|---|---|---|---|
| FY am run | `31 7 * * 1-5` | this session | 5.4 |
| FY pm run | `53 14 * * 1-5` | this session | 5.5 (a quiet stop on half days) |
| FY pm run, half day | one-shot, `run_once_at` `<date>`T11:53:00[America/New_York], for each day in livecal.HALF_DAYS (the first is 2026-12-24) | this session | 5.5 |
| FY weekly | `41 12 * * 6` | this session | 5.6 |
| FY watchdog (recommended) | `12 15 * * 1-5` | a fresh session each time, push notification on | 5.8 |

- CRON_TZ handles daylight saving time. The prompts check `livecal.is_session`, so holidays need no change.
- The scheduler can delay runs that start between 6 and 9 AM Pacific (9 AM to noon ET). The half-day pm at 11:53 falls
  in that band; the 42 minutes to its no-start time absorb it.
- The prompts live in the repository: research/fy/live/prompts/am.md, pm.md, weekly.md and watchdog.md. A task's
  prompt is its file's text. The weekly run compares each task's stored prompt (`get_trigger`) with its file and
  reports a difference.
- The 2026-12-24 one-shot must exist before go-live if the runs start before that date.

### 5.3 Collisions with model 1 and the ANT grading

**Times.**
- **06:12 pre-open and its retry.** The fy am fires at 07:31, after model 1's 06:12-07:20 window. If a model 1 turn (or
  its retry, about 75 minutes after the first run and only before 08:20) is running, the am waits. If the am is
  running when the retry falls due, the retry waits for at most the am's 10 minutes.
- **08:38 backstop.** The am never starts after 08:20, and after 08:25 it only seals, publishes and messages.
- **16:47 close evaluation and 17:23 ANT grading.** The fy pm writes nothing after 15:50, and there is no fy evening
  run.
- **Weekly.** Model 1 does not run on weekends.

**Commits.**
- Turns are serialized, so an fy commit cannot interleave with a model 1 commit made from this session. The 06:00-07:20
  caution therefore holds by construction, and fy never commits in 06:00-07:20 anyway.
- **Explicit paths only:** `git add -- <paths>`, then `git commit -m <msg> -- <paths>`. The pathspec keeps anything
  else that happens to be staged out of the commit. The allowlist is outputs/fy/,
  research/fy/results/live_state_reads.jsonl and research/fy/results/live_resolution_reads.jsonl. The commit is refused
  if any other path would go in. data/raw is ignored anyway and never named.
- **model 1's dirty scope.** fy never writes in research/live, config or src/fearsignal (livecal.DIRTY_SCOPE):
  uncommitted files there stop model 1's runs. fy imports livecal read-only; its `__pycache__` is git-ignored.
- **No leftovers.** fy leaves no uncommitted file in outputs/fy at the end of a turn (staging is under data/raw), so
  model 1's "commit the outputs" step cannot sweep fy files into its commits. The one exception is a failed fy commit,
  which the message reports.
- **.git/index.lock:** 6 retries 10 s apart; the lock is never deleted.
- **Push, as model 1 and the ANT grading do:** `git branch -f main HEAD`, then push main and
  claude/fear-index-ai-stocks-ist8aa, with up to 4 retries. Both branches move together. A non-fast-forward rejection
  means someone pushed from elsewhere: stop and tell. Never force, never rebase in a scheduled run.
- **Commit messages:** "FY `<run_id>`: sealed `<sha8>`" or "FY scores through `<date>`", ending with the attribution
  lines this session uses.
- **Development.** Builders and the orchestrator work in a separate git worktree, or commit before ending a turn. The
  fy runs refuse uncommitted changes to any module they import (section 5.9), so a half-finished edit in the main
  checkout would stop them, as it stops model 1.

### 5.4 The am prompt

```
FY am run: leveraged-fund forecasts, forecast only. Repo /home/user/fear-signal.
PY = /home/user/.venv-edge/bin/python -I. This session's transcript is
/root/.claude/projects/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0.jsonl.
T = today's New York date. Research only: never place, change, review or cancel an order;
call only the Robinhood read tools the plan lists; no option data.
0. Run `$PY research/fy/live/fyctl.py am start`. It prints JSON.
   - status "quiet" (not a session, or this run is already sealed and pushed): stop without a message.
   - status "stop": tell the owner its reason in one line and stop.
   - status "go": go on.
1. Load the schemas of the tools in `calls` with ToolSearch. Then make every call in `calls`
   in ONE message, copying each input exactly.
2. Run `$PY research/fy/live/fyctl.py am finish --transcript <transcript>`.
   - Exit 3: make the calls in its `retry` list once, in one message, and run finish again (once).
   - Exit 20, 30 or 40: tell the owner the printed reason in one line and stop.
   finish saves the results from the transcript, refreshes Yahoo (it refuses inside 06:00-07:20
   and 16:40-17:50), reads the state, writes and seals the am files, commits only its own paths
   and pushes, then resolves and scores what is final and commits and pushes the scores.
3. If finish reports `pushed: false`, run `$PY research/fy/live/fyctl.py publish <run_id>` once.
4. Reply with the text of outputs/fy/runs/<run_id>.msg.txt, verbatim.
Never commit data/raw. Never edit a sealed file or a logged row. After 08:25 ET finish only
seals, publishes and writes the message (it enforces this); you run nothing else but publish.
```

### 5.5 The pm prompt

```
FY pm run: the file for the 3:25pm decision, forecast only. Repo, PY, transcript and rules as in
the am prompt.
0. Run `$PY research/fy/live/fyctl.py pm start`.
   - status "quiet": stop without a message (not a session; a half day at 14:53, whose run was
     at 11:53; or already sealed and pushed).
   - status "stop" or "late": tell the owner its reason in one line and stop.
   - status "go": go on. If the am snapshot is missing, `calls` also holds the am's calls.
1. Load the schemas with ToolSearch; make every call in `calls` in ONE message, copying each
   input exactly.
2. Run `$PY research/fy/live/fyctl.py pm finish --transcript <transcript>`.
   - Exit 3: retry once, as in the am. Exit 20, 30 or 40: tell the owner and stop.
   finish saves the quotes, reads VIX3M and VXN from Yahoo, builds the state from the am
   snapshot (or from disk if the am failed), forecasts, writes and seals the pm files within
   the deadlines, commits only its paths and pushes.
3. If `pushed: false`, run publish once.
4. Reply with outputs/fy/runs/<run_id>.msg.txt verbatim, by 15:15 ET (12:15 on a half day).
Nothing is written at or after 15:50 ET (12:50 on a half day): finish enforces it.
```

### 5.6 The weekly prompt (Saturday)

```
FY weekly: data refresh, universe, checks. Repo, PY, transcript and rules as in the am prompt.
0. Run `$PY research/fy/live/fyctl.py weekly start` (its plan: get_indexes for VIX, SPX and
   NDX, and get_equity_fundamentals for the universe candidates if D2's build needs them).
   quiet or stop: as in the am.
1. Make the planned calls (schemas first; one message).
2. Run `$PY research/fy/live/fyctl.py weekly finish --transcript <transcript>`. It runs: the full
   Yahoo refresh with the attic; manifest.json; the DEV-slice hash check; the universe build
   (D2); gzip of raw saves older than 30 days; the disk and repository-growth report; the
   calendar-horizon check; the half-day task check; and the fast tests
   (`.venv/bin/python -m pytest -q research/fy/live/tests`).
3. Compare each FY task's stored prompt (get_trigger) with its file in
   research/fy/live/prompts/. Report differences; change no task.
4. Commit only outputs/fy/universe/, outputs/fy/ops/ and the read logs; push as the runs do.
5. Message the owner only when something needs action, in at most 4 lines: data problems, a
   failed test, a half day within 45 days without its one-shot task, growth over budget, the
   calendar horizon within 90 days, prompt drift.
```

### 5.7 Half days, holidays and daylight saving

- **Holidays.** The cron fires; `start` returns quiet and there is no message.
- **Half days.** The am runs as usual. The pm cron at 14:53 returns quiet: the market closed at 13:00, and the one-shot
  at 11:53 ran the pm with times from `close_utc`. If the one-shot did not run, the 14:53 `start` returns "stop: half
  day, no pm run was made" and the owner is told.
- **One-shot tasks.** One per day in livecal.HALF_DAYS. 2026-12-24 is six days away and must be created at setup; the
  weekly run reports any half day within 45 days that lacks its task.
- **Daylight saving.** CRON_TZ keeps the triggers at New York time, and livecal converts to UTC. Tests cover Monday
  2027-03-15 and Monday 2027-11-08, the first sessions after the switches.

### 5.8 The watchdog

- **What.** A fresh session at 15:12 ET on weekdays (`create_new_session_on_fire`, push notification on). It needs
  neither data/raw nor Robinhood.
- **How.** `git fetch origin main`, then `git cat-file -e origin/main:outputs/fy/runs/<T>_pm.csv`. Whether T is a full
  session comes from research/fy/live/sessions.json, a committed list of sessions and half days that the builders
  generate from livecal, so the check needs only the standard library.
- **Then.** If T is a full session and the file is missing, one line: "FY pm file for `<T>` is not on the remote at
  15:12 ET; the 3:25pm read has no file yet." Otherwise it ends silently.
- It never runs the pipeline: it has no data.

### 5.9 When to stop and tell the owner

| Condition | Found by | Action |
|---|---|---|
| data/raw/letf/bars, manifest.json, rates.parquet or vix.parquet missing | start | stop and tell: the git-ignored data set is missing; rebuild with `letf_data.py all` outside 06:00-07:20 and 16:40-17:50 |
| the parameter file missing, or its sha256 differs from the committed .sha256 | start | stop and tell |
| uncommitted or untracked changes in any module the run imports, or in the parameter, cost or universe files | start | stop and tell: forecasts must come from committed code |
| the guard self-check fails (check_window's signature, DEV_END, HO_END) | start | stop and tell |
| the run lock is held, or another run's lease is live | start | stop and tell (an expired lease is taken over) |
| not a session | start | quiet |
| started after the no-start time | start | one line; nothing written to outputs |
| required RH calls still missing after one retry | finish | go on with the fallbacks; flag; say so in the message |
| a non-allowlisted Robinhood tool in the run's stretch of the transcript | finish | stop and tell |
| fewer than 80% of pair leaders forecast | forecast | do not seal; tell; a rerun is allowed before the deadline |
| quarantine, or a ledger or log chain mismatch | seal | stop and tell |
| the commit or push still fails after the retries; a non-fast-forward rejection | publish | tell |
| `suspect_jump`, `source_conflict` on a pair leader, `yahoo_revision` | am, weekly | a message line, not a stop |
| less than 5 GB free on disk | start | tell |
| growth over budget, the calendar horizon within 90 days, a missing half-day task, prompt drift | weekly | tell |

**Exit codes of fyctl.py:** 0 done; 3 retry these calls; 10 quiet; 20 stop and tell; 30 deadline passed (tell); 40
hygiene check failed (tell).

---

## 6. Tests the builders must write

Run with `cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/live/tests`. No network: yfinance is
replaced by a fake module, and every function that reads the clock takes an injected `now`.

### 6.1 Fixtures: real shapes, synthetic values

- **The fixture maker.** research/fy/live/tests/make_fixtures.py, run once by a builder outside the production
  windows. It takes one real saved result of each tool and writes a fixture with the same keys, types, string formats
  (decimal strings with the same number of places, ISO times with the same zone suffix), list lengths and envelope
  (inline text; a list of parts; the saved-file notice plus the saved file as a JSON array of parts). The values are
  synthetic: prices from a seeded random walk, random volumes, dates moved into a synthetic calendar. The guide text
  is kept.
- **Sources.** This session's stored results already hold `get_equity_historicals`, `get_equity_quotes` and
  `get_earnings_calendar`. `get_index_quotes`, `get_index_historicals`, `get_equity_fundamentals` and `get_indexes`
  are captured in the first rehearsal (section 6.8).
- **A test checks the scrubber:** no numeric string of the source survives in a fixture; no key outside the source's
  key set appears; no digit string of 8 or more characters appears (the read tools used return no account data, and
  the test keeps it that way).
- **Committed fixtures:** research/fy/live/tests/fixtures/rh/*.json, and small synthetic transcripts in the real JSONL
  record shapes (assistant tool_use, user tool_result, timestamps, a subagents folder).
- **Why synthetic values:** raw market data stay out of git (vendor terms, .gitignore), and no LIVE number enters a
  test.

### 6.2 The parser (rh_save.py)

- **Envelopes:** an inline JSON string; a list of text parts; the saved-file notice with is_error false and the saved
  file as a JSON array of parts; a notice pointing to a missing file (failed, with the reason).
- **Errors:** is_error true; JSON with an `error` key; truncated JSON.
- **Matching:** an exact input matches; reordered symbols match with a warning; a missing symbol, another window,
  another adjustment_type or a missing interval does not match, and the difference is reported; calls before the plan
  time are ignored; two runs' calls in one transcript go to their own runs.
- **Retries:** two attempts, the first failed: the second is saved. Two successful attempts: the latest is used and
  both are listed. A third copy after the save becomes an `_r` file; nothing is overwritten.
- **Transcripts:** calls in a subagent file; calls split across two files after a compaction; unrelated tools (option
  tools from old runs) ignored; a non-allowlisted Robinhood tool inside the run's stretch returns code 20.
- **Per tool:** an extra symbol is an error; a missing symbol is `no_data`; a bar outside the window is an error;
  interpolated bars are kept and marked unused; `begins_at` not at 00:00Z is an error; quotes with `closes_error` (a
  batch above 20) are fine; a `previous_close_date` other than the session before T is flagged; earnings with
  `next_start_date`; index quotes with a `restricted` entry (RUT's shape); the `get_indexes` shape.
- **Agreement with model 1's decoder:** for every fixture, fy's decoder and earnings_pit._results return the same
  object.
- **Saving:** the file layout; the MANIFEST.jsonl line; the sha256 of the exact text; never overwriting (an existing
  file with another tool_use_id gives an `_r` file); a second run is a no-op.

### 6.3 Refresh and merge

**Refresh, with a fake yfinance returning scripted frames:**
- an incremental append when the overlap matches;
- a 1-for-10 reverse split in the new rows: full download, the old file in the attic, equal returns over the common
  range;
- a common-factor mismatch in the overlap without a split row: full download;
- a mismatch that is not a common factor: quarantine, the stored file unchanged, a flag;
- a symbol failing in its batch is retried alone, and listed if it fails again;
- a new fund gets a full download; a reused ticker (history starting after the stored end) is not merged;
- with an injected clock: no batch starts at 06:05, 07:19, 16:41 or 17:49; batches start at 07:21, 14:55 and 17:51;
  the 5-minute budget stops cleanly;
- writes are atomic (a crash between the temporary write and the replace leaves the old file intact), and the
  manifest matches the files.

**Merge, in the state:**
- RH and Yahoo on different split bases: the splice shows no jump;
- Yahoo 3 sessions stale: RH supplies the sessions;
- RH without T-1 for one name: Yahoo, with `src_yahoo_last`; neither: `state_stale`;
- an interpolated RH bar is ignored;
- an underlying with a dividend: RH `all` returns equal Yahoo's (close + dividend) / previous close returns within
  2e-4;
- an unadjusted reverse split gives `suspect_jump`; returns that disagree give `source_conflict`;
- three halted sessions exclude the fund; a fund with 59 sessions is excluded (D2's floor);
- pm: a split effective today (`adjusted_previous_close` / `previous_close` = 10) gives the fund's move on the adjusted
  basis; an ex-date today (ratio 0.98) gives `exdiv_today`; a quote `previous_close` that differs from the am's T-1
  close gives `close_revised`.

### 6.4 State-read hygiene

The ten tests of section 2.6.

### 6.5 Files, locks and failures

- **Schemas:** every output file's columns, order and types; unique forecast_ids; the three exit probabilities sum to
  1 within 1e-9.
- **Crash injection in seal** after staging, after each `os.replace`, after the log rewrite and before the ledger
  line: the next command recovers (rolls forward) or quarantines. Nothing is duplicated or lost.
- **Append-only:** one byte changed in an old row of letf_forecasts.csv makes seal refuse; re-appending an identical
  row is a no-op; a different row with an existing id is refused.
- **The ledger chain** verifies, and a broken chain is detected.
- **Idempotence:** `finish` twice gives one sealed run and no duplicate rows; `--rerun` gives `_r1` with
  `supersedes`; a rerun after the deadline is refused.
- **Locks:** with two processes, the second fails at once; a killed holder releases the lock; a live lease blocks
  another run; an expired lease is taken over and recorded.
- **Deadlines, with an injected clock:** a pm started at 15:36 writes nothing; a pm whose compute would cross 15:50
  stops before writing and leaves outputs untouched; an am at 08:21 is a quiet stop with one line; the half day
  2026-12-24 (12:15, 12:35, 12:50; the 14:53 start is quiet); the holiday 2026-12-25 is quiet; the UTC times on
  Mondays 2027-03-15 and 2027-11-08 are right.
- **Partial failure:** an underlying that raises in compute gives its funds `no_forecast`; below the 80% floor the run
  is not sealed.

### 6.6 Git and schedule

- **In a temporary repository with a bare remote:**
  - publish commits exactly the allowlisted paths; a stray staged file elsewhere stays staged and uncommitted;
  - a commit that would include anything else is refused, and data/raw is never staged;
  - with .git/index.lock present it retries and gives up without deleting the lock;
  - it pushes both branches;
  - a remote that moved (non-fast-forward) returns code 20, and nothing is forced;
  - a remote that fails twice and then works is pushed on the third try.
- **model 1's scope:** after a full run on the fixture world, git status is clean in research/live, config and
  src/fearsignal.
- **Prompts:** each prompt file names only allowlisted tools; says "never place, change, review or cancel an order"
  and "never commit data/raw"; its times equal config.json's.
- **sessions.json** equals livecal's sessions and half days over its horizon.

### 6.7 Resolution and scoring (the operations side)

- **resolve on synthetic bars:**
  - take-profit by an open gap; by a touch;
  - stop on the close;
  - a touch and a stop in one session gives the stop, flagged ambiguous;
  - time exit at H; the earnings cut;
  - a split inside the window (one RH call, one basis); a distribution inside the window;
  - not resolved until settled (the newest bar is not used); Yahoo used after two final sessions;
  - void cases (halt, no entry close); a source conflict is flagged;
  - dates on or before 2026-11-27, and rows not yet due, are refused.
- **score:**
  - the log score with the 1e-4 floor; Brier; D1's pair weighting for d_run;
  - letf_scores.csv has only its columns (no category, no realized return);
  - a run's row is written only when the run is complete; corrections append with `supersedes`;
  - promotion.json changes only at a look: at 11 complete clusters no statistic is written; at 12 the look is.
- **The outcome store** is git-ignored (`git check-ignore`) and read only through score.py (an import test).

### 6.8 Timing and rehearsal

- **A slow test**, run weekly and before go-live: the real forecaster on a synthetic universe the size of the
  reconciled one (about 70 underlyings and 129 funds, and 130 and 260), N = 20,000, 4 workers. It asserts that the
  forecast step takes less than 6 minutes and records the time per underlying.
- **Two rehearsals before go-live**, by hand, outside the production windows (for example 10:30 ET on two different
  weekdays). Run `fyctl.py am start --rehearsal` with real calls; rehearsal runs write to outputs/fy_rehearsal/ (never
  committed) and never to outputs/fy. Check the timings against section 4, the saved files and the log lines; then do
  the same for the pm. Two clean rehearsals are the go-live gate.

---

## 7. Code layout (proposal)

**research/fy/live/:**

| File | Job |
|---|---|
| fyctl.py | the command line: check, start, finish, publish, rerun, resolve, score, weekly, status. It puts the repository root and src/ on sys.path itself, as rh_bars.py does, because `-I` adds neither |
| config.json | times as offsets from the close, caps, batch sizes, the tool allowlist, index ids, paths, size budgets |
| plan.py | builds a run's calls from the universe snapshot and the open rows |
| rh_save.py | transcript reader, decoder, matcher, validator, saver |
| yahoo_refresh.py | incremental and full refresh, attic, quarantine, intraday reads, fallback prices; the no-go windows |
| state_read.py | the forecast-only state read (section 2) |
| run.py | am and pm: the state, then D1's forecaster and comparator, then D2's rows, into staging |
| seal.py | staging, sealing, logs, ledger, recovery |
| gitops.py | commits with an explicit path allowlist; push; retries |
| runlock.py | the flock and the lease |
| resolve.py, score.py | the outcome path and the scores (sections 2.5, 3.5) |
| universe_build.py, hook.py, message.py | D2 |
| prompts/am.md, pm.md, weekly.md, watchdog.md | the task prompts |
| sessions.json | sessions and half days, for the watchdog |
| tests/ | section 6 |

**research/fy/code** keeps D1's fy_model.py (pure) and fy_fit.py (guarded DEV fits).

---

## 8. Reconciliation with D1 and D2

| Topic | D1 | D2 | D3's decision or recommendation |
|---|---|---|---|
| Where live reads live | research/fy/code/fy_state.py, fy_resolve.py, fy_score.py | research/fy/live/state_read.py | Everything that reads LIVE data goes in research/fy/live/ (state_read.py, resolve.py, score.py). research/fy/code stays the guarded DEV tree, so the import-graph test has one rule |
| Raw locations | data/raw/fy_earnings_pit/ | data/raw/robinhood/fy/`<run>`/, data/raw/fy_live/ | data/raw/letf/live/ for all of it (the task's location) |
| State lookback | 1,260 sessions (filter), 252 (EWMA) | at most 300 sessions | Caps per purpose: 1,260 for underlyings (D1's filter), 63 for funds, 60 for VIX, 10 for rates. A 300 cap needs D1's filter start rule changed first |
| am run and refresh | | am at 06:40, disk only; Yahoo at 18:10 and 05:35 | am at 07:31 with its own Yahoo refresh and RH calls; no evening or 05:35 refresh |
| "Yahoo is never called by a forecast run" | D1's hygiene section | | Kept in substance: the forecaster never calls Yahoo. The am task's refresh is a separate step, outside model 1's windows; the pm's two-symbol read is D2's |
| pm calls | | quotes at most 20 per batch; earnings (3) and fundamentals (2) at the pm | quotes at most 75 per batch (the quote block suffices); earnings and fundamentals at the am, repeated at the pm only if the am failed. Adding the 3 calendar calls back to the pm costs about 2 s if D2 wants them |
| Resolution source | Yahoo primary, RH check | official bars | RH settled bars primary; Yahoo as check, and fallback after two sessions (model 1's rule). RH is the owner's broker's data, and Yahoo had two unexplained level shifts this month |
| Comparators | one (EWMA, λ 0.94) | C0 (63-session RV), C1 | Not D3's choice. letf_forecasts.csv carries columns for the reconciled set |
| Scored set and log size | 40 exits x 260 funds; 8,000 scored rows a run | X1 for pair leaders; a 60-spec grid | S is declared in the parameter file; the log holds at most 2,000 rows a run, else per-run shards; the committed grid is at most 400 KB |
| Outcome visibility | open item 1 | | A closed store under data/raw; letf_scores.csv per run, without categories or returns. The orchestrator confirms |
| Running statistics | a weekly Newey-West t of daily d_run | | None before a look (model 1's never-aggregate discipline). promotion.json holds only counts between looks |
| Independence with longer holds | clusters merge episodes within 21 sessions (H at most 21) | asks D3 how to count overlapping 30-session holds | Merge window = the longest scored hold: 21 with D1's grid, 30 if X1 is scored, 63 if D2's whole grid is. Scored windows of different clusters then never overlap. The cost is fewer clusters |
| Data-set identity | records file sha256 | | Add DEV-slice hashes; keep replaced files in the attic |
| letf_data.YAHOO_BLACKOUT | | assumes Yahoo at 14:53 | Reduce it to model 1's two windows (the edge windows closed with A13) |
| Ledger | | one line per sealed file | One line per sealed run listing its files, hash-chained |
| Scores location | | outputs/fy/scores/ | outputs/fy/letf_scores.csv and outputs/fy/promotion.json (the task's names) |
| Watchdog | | | New: a fresh session at 15:12 checks the remote |

---

## 9. Hygiene record of this design

**LIVE data touched.** All of it outside the production windows (between 02:00 and 03:10 ET), for shapes only; no
value is used anywhere in this design:
- data/raw/robinhood/bars_batch1_20261113_20261216.json (model 1's saved bars, 2026-11-13 to 2026-12-16): key sets,
  session values, the count of interpolated bars, begins_at time parts and result keys, at 07:35:41-07:35:48 UTC;
- data/raw/earnings_pit/20261217T214833Z_C6Hs6LEW.json: its key and type shape, at 07:35:41 UTC;
- Robinhood results stored in this session's transcripts and saved-results folder: the key and type shapes of
  `get_equity_historicals`, `get_equity_quotes` and `get_earnings_calendar` (about 07:06 UTC), the count of
  saved-file notices (07:39 UTC), and call and result timestamps for the latency figures;
- one Robinhood call: `get_indexes` for VIX, VIX3M, VXN, SPX, NDX and RUT at 07:49:22 UTC (02:49 ET), to see which
  indices are served and their ids. The result holds no values.

These reads are logged in three lines appended to research/fy/results/live_state_reads.jsonl, with a `reader` field
starting "D3 design"; two of them are marked RETROACTIVE.

**Scheduled tasks.** list_triggers was read (read-only) for the times and prompts of model 1's routines and the ANT
grading. Other tasks on the same login run in other sessions and are not described here.

**Computed.** Synthetic benchmarks only, with no market data: the scratch scripts bench.py, bench_sim.py,
bench_io.py, io_bench.py and shapes.py in
`/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/d3/`. They can vanish;
section 4.1 is the record of their numbers. Repository and output sizes were read with du.

**Not done.** No guarded loader was called. No fit. No return, growth, hit rate or performance of any fund,
underlying or rule was computed. No Yahoo download. guard.check_window is untouched, and FINALISTS.json does not
exist. Nothing in the repository was written except this file and the three log lines.
