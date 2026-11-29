# Verification before the prospective code lock (round 2)

Date: 2026-11-28. Scope: commit 65fd237, the fixes for PR-1..PR-11 and
HV-1..HV-9, before `config/trading_prospective.json` pins the code tree.

**Method.** A multi-agent workflow ran 141 agents.
- Seven finders each took one lens: locks, calendar, statistics,
  monitors, replications, docs and regressions.
- Each BLOCKER or MAJOR finding went to three independent skeptics told
  to refute it, and survived only with at least two "real" votes. Each
  MINOR finding went to one skeptic.
- A completeness critic then looked for what the lenses missed, and its
  findings were verified the same way.
- No agent changed the repository, and none ran a once-only read.

**Outcome.**
- 63 findings were confirmed. They reduce to the 17 defects below
  (L-1..L-17), all fixed or declared before the lock.
- 11 findings were refuted.
- Severity is the skeptics' consensus. The two BLOCKERs were downgraded
  to MAJOR: the code failed safe (it refused, never misread).

## Confirmed and fixed

| id | finding | fix |
|---|---|---|
| L-1 | **An unscheduled NYSE closure in the sample made the locked read refuse forever.** The sample came from a static holiday table, the vendor has no bar for a day of mourning (the repo's own cache lacks 2025-01-09), and only a change to the locked tree could fix it. The chance of at least one such closure in 19 months is roughly 25–35%. | The sample is the first 400 sessions the NYSE actually held. `--closed DATE --calendar-reason TEXT` declares a closure at the read. It is accepted only if neither dataset has a bar for any name that day, and it is logged before any outcome. Tests cover a closure, a closure with bars (refused) and a non-session (refused). |
| L-2 | **The firings log sat in a tracked folder**, so the prescribed in-place checkout would delete it once committed. Logged firings, which are meant to stand, would then vanish from the read. This is the PR-2 failure mode, fixed for the marker but not for this log. | The log moved to `data/raw/nd_monitor_firings.jsonl`, which is git-ignored like the marker. It is hashed and copied at the read. |
| L-3 | **Firings logged after the sample's end entered the read's starting tier**, against "its tier at the end of the sample". Two skeptics refuted this as following the declared rule; three confirmed it. | The read merges only firings logged with `as_of` ≤ the sample's end. |
| L-4 | **After a committed read, `trading-live` applied in-sample firings again.** A claimed P2-1 with one in-sample demotion ran at Tier 1, not Tier 2. | After the read, the live monitors count only events signalled after the sample's last countable signal, with their own firings (the log records each firing's count, `after`). `live.live_monitors` is tested. |
| L-5 | **An empty ND1 trade set crashed** `trading-live` from sample session 22 (about an 80% chance on 2026-12-30), and after the marker, the read. The engine returns a frame with no columns. | Typed empty frames in `closed_nd1_events`, `episode_stats`, `p21` and `ir_post_all`. A sample with no closed event gives Tier 0, as declared. Tests cover the empty paths. |
| L-6 | **The declared command could not log an environment reason.** The CLI had only `--rerun-reason`, and yfinance (needed by the refreshes, never by the read) was a blocking package. | Added `--env-reason`. The check is now Python (major.minor) plus numpy, pandas, scipy and pyarrow. yfinance and a de-duplicated digest of every package are recorded only. |
| L-7 | **The name-count floor was 90% of the sample's own median**, so a name missing for the whole sample was never caught. | The floor is 90% of the 134-name universe, applied to closes and opens. Per-name coverage is recorded. `trading-data` now retries tickers the batch request missed, as `fearsignal live` does. |
| L-8 | **Model 1's panel was never checked**, though it drives every ND1 signal and all of P2-2. | Its dates must equal the sample, and its eligible-name counts must meet the same floor. |
| L-9 | **A broken SNDK bar in the hash-locked holdout pull** (2026-11-23: NaN close beside a stale low) would make `data.live_panel` raise once Yahoo backfills that gap. That stops the read, `trading-live` and `fearsignal live`. | Only overlap rows usable in both pulls enter the alignment factors, by `to_panel`'s rule, and errors name the ticker and date. Every existing panel (dev+holdout, the v3 estimation panel, the live panel) is byte-identical before and after. A simulated backfill raised before and passes now. |
| L-10 (superseded: redesigned in rounds 3 and 4, R3-1 and R4-2..R4-4; the archive is now a union of pulls, with fills and a raw-close same-company test) | **Names the vendor stops serving drop out of the read with all their sample events**, because each refresh overwrites its cache. Acquisition targets are the likely ones, and a takeover premium is a large loss for a bearish signal, so the loss biases P2-1 toward a claim. | Each live pull is archived per ticker (`archive.py`). A ticker that is missing, truncated or whose returns disagree with the archive (history replaced under a reused symbol) is restored whole from the archive. The read lists every restored name. It had to be in place before the sample's first refresh. |
| L-11 | **Firings were keyed by event index.** A revision that adds an earlier event re-keys a demotion, which was then logged and counted twice, giving Tier 0 from Tier 2. The read and live also merged the log differently. | Each firing records the event it fired on (signal date and ticker) and is matched by that identity. Demotions closer than 40 events apart count once. One merge function serves the read and live. Tests cover a shifted index (the old code counts two) and the spacing rule. |
| L-12 | **`decide()` saw only a recomputed suspension**, so a logged-only guard firing gave "Tier 2, P2-1 claimed" with no pending review. A claim after a suspension was also recorded as Tier 2. | `nd_monitor` returns the merged `pending_review`, which is a suspension or a second demotion (declaration DEMOTION). On a claim it gives Tier 0 with `ND_tier_after_review: 2`. |
| L-13 | **The demotion's s.e. was CR1 by episode**, from 3–12 episodes per 40-trade window, and undeclared. On ND1's own dev events it demoted ND at event 85. At the dev effect (`outputs/trading/monitor_oc.json`) it demoted in 37% and suspended in 21% of 110-event samples, and ended at Tier 0 in 44%. | Both monitors use the per-trade s.e. of the mean, declared with operating characteristics computed from dev episodes (`research/trading/monitor_oc.py`). <ul><li>At the dev effect, false alarms fall to 22% (at least one demotion), 6% (guard) and 24% (Tier 0 by the end).</li><li>When the edge is gone (zero), detection is slightly lower: Tier 0 in 67% of samples against 71%.</li><li>At −1% and −2% per event it is higher: 83% against 82%, and 94% against 93%.</li></ul> (Corrected in round 3. The first version quoted a scratch run and said "the same or better".) |
| L-14 | **The read could lose or confuse its own record:** <ul><li>a malformed calendar or firings log crashed it after the marker;</li><li>two concurrent reads both ran as "first";</li><li>a failed `git log` read as "no earlier read";</li><li>a re-read overwrote the first result;</li><li>inputs were hashed only at the end;</li><li>`declaration_record` hashed an unchecked working tree.</li></ul> | <ul><li>A malformed calendar is "not computable" and a corrupt log refuses before the marker.</li><li>An exclusive lock serialises reads.</li><li>A git failure refuses.</li><li>Every read is kept as `read_<time>.json`.</li><li>Inputs are hashed before and after loading, copied, and logged in the marker.</li><li>`declaration_record` requires a clean tree, HEAD's src tree, and committed locked files.</li></ul> |
| L-15 | **The replication rules were weaker than declared:** <ul><li>`calendar_covers` trusted the file's own `windows` list, so an empty calendar passed and the survivors became computed zeros (PR-3's failure mode);</li><li>"v2's method" was not in the repository;</li><li>the episode p used a normal reference with 10–20 clusters;</li><li>RF was re-selected among RF1–RF3 on the sample.</li></ul> | <ul><li>`calendar_covers` checks the data: rows per month, names per quarter, and a fetch after the sample.</li><li>The method is committed in `research/trading/earnings_calendar.py`.</li><li>p comes from t(G−1).</li><li>RF is the declared RF1, by the 2026 read's A1/A2 (`backtest.rf_criteria`, which reproduces the 2026 read exactly).</li></ul> |
| L-16 | **Smaller defects in docs and code:** <ul><li>`docs/TRADING.md` still said no prospective criterion was declared;</li><li>LOG.md still said "IV beats σ̃", and its last entry was stale;</li><li>H_VOL.md miscounted bars (HV-6) and said neither period had exclusions;</li><li>`forecast.py`'s comment said 2023–2026;</li><li>`hvol.main` checked the code state after logging its start;</li><li>live records contained NaN tokens (invalid JSON) under pandas 3;</li><li>the P2-2 test did not call `p22`.</li></ul> | All corrected. The P2-2 test now runs the read's own branch: no refits, frozen v3's A and s, p = Φ(t). |
| L-17 | **The $5 price floor reads split-adjusted closes**, so a split after the sample can move a name across the floor for earlier sessions. | Kept and declared. Dev and 2026 applied the floor the same way, to closes from a later download, so the read uses the method that selected ND1. |

## Refuted (11)

All were judged not to be defects of the declared design:
- the declaration being re-keyable at a later commit with the same tree
  (that is the documented lock model);
- no commit-time check of the declaration (the read's refusals are all
  declared);
- the risk-yardstick rule checking only h = 20 (it is declared that way);
- placebo draws depending on pre-sample RNG use (one Monte Carlo draw of
  the named procedure);
- PR-10's open item (closed by the replication section);
- the monitors' 40-event refractory being undeclared (written before any
  data, the same in code and docs, with no effect on any outcome);
- the R-HVOL2 scope wording;
- H_VOL.md's read order;
- σ̃ "beats" EWMA in the 2026 re-check (the sentence states the point
  estimates; its significance is given beside it).

## Not checked, open

- How Yahoo and yfinance will behave in 2027–28 (schema, rate limits,
  backfills, purges) could only be simulated.
- Numerical reproducibility on another machine was not tested. BLAS and
  summation order could move a p-value near 0.05 in its last digits.
- Model 1's own prospective read (`fearsignal prospective`, sample from
  2026-11-24) uses a single download at read time. It shares the purge
  exposure of L-10 but is a separate, already-running pre-registration.
  The archive is available to it, and any use needs its own logged
  amendment.
- An unscheduled early close would not be in the half-day table, so an
  ND1 signal on such a day would not be excluded as dev's rule excludes
  half days. Unscheduled early closes are rare, and none is listed for
  2023–2026.

## Round 3: verification of the L fixes (2ba0ae5)

**Method.** Six finders took one lens each (read path, monitors, data,
statistics and reported rules, docs, regressions), followed by skeptics
and a completeness critic, as in round 2. A container restart interrupted
the run, and it resumed from its journal.

**Outcome.** The finders reported 31 findings, which reduce to 14 defects.
All are fixed before the lock. Severity is the finders' unless the
skeptics settled on another.

| id | finding | fix |
|---|---|---|
| R3-1 | **The L-10 archive was itself flawed.** <ul><li>A rejection was permanent: one provisional or revised bar among the 19 seeded bars froze a name for good. `merge` then served the stale series.</li><li>A reused symbol, a restarted history or a NaN stretch was accepted once the new series had grown back, overwriting the old company's bars, after which `data.live_panel` raised.</li></ul> Three finders, BLOCKER/MAJOR. | The archive is the union of every pull. <ul><li>The new pull wins wherever it has a usable bar, so the archive is never frozen.</li><li>Archived bars fill only dates the pull lacks, put on the pull's basis by per-ticker constants (dividends; splits, with volume the other way).</li><li>A pull whose prices are not a constant multiple of the archive's on shared dates, or that shares none, is another history and is never merged.</li><li>Writes are atomic (R3-10).</li></ul> |
| R3-2 | **The monitors' merge and logging rules disagreed.** `merge_firings` re-spaced logged demotions on today's positions; `_new_firings` logged by a different rule. So a logged firing could stop standing, and a counted one could go unlogged (MAJOR). | **The log is the state.** <ul><li>Logged firings stand as they are, never re-spaced, and are placed by event identity.</li><li>The recomputation adds only firings at least 40 events from every standing one, and logs each one it adds.</li><li>The read and live share this rule.</li></ul> |
| R3-3 | **Interim firings lapsed.** Firings logged after the sample's end and before the read left once the read applied (MAJOR). | They are carried: after the read they stand on top of its tier, counted but never re-logged. |
| R3-4 | **Empty rows passed `window()`.** A date in the index with no usable bar counted as absent, but stayed in the data, so the statistics could run on 401 dates (MAJOR, skeptics MINOR). | `data.to_panel` and `market_data.load` drop dates with no usable bar. No existing input has one, so no panel changes. |
| R3-5 | **`calendar_covers` could still raise** (a null fetch time, a zoned report date) after the marker (MAJOR, skeptics MINOR). | It never raises. Report dates are read as written (YYYY-MM-DD), and `survivors` adds a second net. |
| R3-6 | **The firings log was validated loosely.** A string `event`, a zoned `as_of`, a null `after` or `at_event: true` passed, then failed after the marker (MINOR). | Every field of every line is checked before the marker, on the byte copy. |
| R3-7 | **Two inputs escaped the load hashes.** The firings log was parsed before the first hash, and a calendar appearing mid-read was used uncopied (MINOR). | <ul><li>Hash first.</li><li>Parse the firings from the copy.</li><li>An input absent at load that appears later refuses.</li><li>An absent calendar is not computable.</li></ul> |
| R3-8 | **`code_state` trusted `git status`.** A failed query read as clean, and skip-worktree files were invisible (MINOR). | Every git call checks its exit status. The read and `declaration_record` also require every `src/fearsignal` file on disk to equal HEAD's blob, with nothing untracked. |
| R3-9 | **A closure outside the sample was accepted** (for example 2028-07-05 alone) (MINOR). | Refused unless it is inside the resulting sample. |
| R3-10 | **Archive files were overwritten in place**, so an interrupted write broke every later run (MINOR). | Write to a temporary file, then rename. |
| R3-11 | **The L-9 overlap rule had two edge cases.** It refused a ticker whose lows were all missing in one pull, and passed a single usable row unchecked (MINOR). | <ul><li>Factors come from rows usable for that field.</li><li>Lows are checked on fully usable rows.</li><li>Each factor needs two rows.</li></ul> Every real panel is unchanged. |
| R3-12 | **The calendar's timing rules were off.** The row floor hit July 2028, which no event uses, and the merge stamped the newest fetch, so one late file passed "fetched after the end" (MINOR). | <ul><li>The floor applies to months complete by the end.</li><li>The merge records the earliest counted fetch, ignores calls outside the declared windows, prefers the newest duplicate, and treats a null payload as a failed call.</li></ul> |
| R3-13 | **`trading-live` would stop from 2028-09-07**, when ticket dating asked for 80 future sessions (MINOR; one skeptic refuted it as a documented fail-safe). | It asks for 25, so it runs until about 2028-11-20. The 2029 tables are due by then, an ordinary change after the read. |
| R3-14 | **Docs and messages were wrong in places:** <ul><li>L-13's operating characteristics;</li><li>"L-1 to L-16";</li><li>the last countable signal after late closures;</li><li>per-name coverage not written as claimed;</li><li>two undocumented refusals (the caches' end session, the clean tree);</li><li>stale docstrings in live.py and data.py, and TRADING.md's Tier 2 row;</li><li>`fcntl` undeclared (MINOR).</li></ul> | All corrected. Coverage now lists every universe name, for closes, opens and model-1 eligibility. The read declares Linux or macOS and refuses clearly elsewhere. |


## Round 4: verification of the R3 fixes (b186bb6)

**Method.** Four lenses: archive and data, monitors, read path, and docs
with regressions. A container restart stopped the run after three finders.
Their 14 findings were fixed without waiting for skeptic votes, because
each came with a reproduction. Most also came with a tested patch.

**Outcome.** 14 findings reduce to 11 defects (R4-1..R4-11), all fixed
before the lock. Every existing panel and backtest input is byte-identical
before and after.

| id | finding | fix |
|---|---|---|
| R4-1 | **The interim carry double-counted in-sample firings** (two finders, MAJOR). A firing on an in-sample event first logged after the sample's end (a skipped run, or a revision) was counted by the read's recomputation, then carried again after the read: L-4's failure returned through R3-3. | `interim_firings` carries only firings on events signalled after the sample's last countable signal (by `at_event` when there is no identity). A demotion within 40 events of one the read counted is the same demotion. The read's counted positions reach live through `read.json`. |
| R4-2 | **A dividend revision looked like another company** (MAJOR). "Same company" was judged on adjusted closes, so a revised or dropped dividend adjustment froze 48 of 53 dividend payers in one scenario. | Same company is judged on raw closes, which dividends never move. Fills take the dividend factor of the five nearest shared dates. |
| R4-3 | **The union never forgot a bar** (MAJOR). A bar served once on a holiday or closure day was filled back forever, and the read refused ("extra" dates, or a closure with bars). | Fills and restored series are limited to sessions: dates on which some name in the pull has a usable bar, or that the archive holds for 90% of names. Other archived bars are purged. |
| R4-4 | **The archive's edge rules were too loose** (MINOR): <ul><li>a pull sharing a single date with the archive was merged;</li><li>a bar counted as usable from its adjusted close alone.</li></ul> | At least 3 shared dates are needed, and a usable bar has every price field of its kind. |
| R4-5 | **A dividend revised inside the November overlap stopped every live run for good** (MAJOR; this predates round 3). | A single step in the adjusted ratio takes the junction's constant and is reported in `alignment_notes`. Two steps still refuse. Raw closes and lows stay strict. |
| R4-6 | **R3-11's per-field rule reversed two of 2ba0ae5's protections** (MINOR). | Fully usable rows again, ignoring a field only when one pull lacks it on every overlap row. Two usable rows per ticker. |
| R4-7 | **Model 1's prospective loader counted its 400 sessions before empty dates were dropped** (MINOR). | It counts only dates on which some name has a usable bar. |
| R4-8 | **Firings-log appends were neither serialised nor de-duplicated** (MINOR). A concurrent run turned one demotion into two. | A lock around read-compute-append, one atomic append on a fresh line, and repeated lines count once. |
| R4-9 | **A firing of no known count was silently ignored** (MINOR). | Dates must be written YYYY-MM-DD. Counts must be the pre-read count or a read's post-read count, or the read or live refuses. Firings of an earlier read's post-read count are carried after a re-read. |
| R4-10 | **The declaration file and untracked files were still judged by `git status`** (MINOR). | `frozen.committed_spec_hash` compares `git hash-object` with HEAD's blob, and `code_state` uses `--untracked-files=all`. |
| R4-11 | **The calendar was checked only after the marker** (MINOR), and the merge stamped superseded fetches. Also two stale descriptions. | The read checks coverage before the marker and refuses unless `--without-calendar REASON` is logged. The merge uses only the newest call per window and symbol and stamps the earliest call used. The descriptions are fixed. |

The docs-and-regressions lens and the critic did not run before the
restart. Their work is covered by the full suite and by end-to-end reruns
at the lock commit (see the LOG).

## Round 5: verification of the R4 fixes (3c869db)

**Method.** Three finder lenses (the round-4 code, docs and regressions,
an end-to-end adversary), then skeptics (three per MAJOR finding, one per
MINOR) told to refute each finding, then a completeness critic. 49 agents
in all. No finding was refuted by its skeptics. One of the critic's
findings was refuted, and another was confirmed with its severity
contested (MAJOR, MINOR, MAJOR).

**Outcome.** 26 confirmed findings reduce to 14 defects (R5-1..R5-14), all
fixed before the lock. Every existing panel and backtest input is
byte-identical before and after (18 digests, from the dev panel to the
backtest rule features).

| id | finding | fix |
|---|---|---|
| R5-1 | **A placeholder served for 90% of names on a closed day was put back forever** (four finders and the critic, MAJOR). R4-3's vendor-wide clause never consulted the exchange calendar: a weekend, holiday or closure placeholder held for 121+ names was refilled by every merge and never purged, so the read refused ("extra" date), or a declared closure refused and an undeclared one ran on a wrong sample. | Only final bars of scheduled sessions are archived (weekdays not in the closure table, which now also lists 2023–2025 and matches the vendor's history day for day), and the vendor-wide clause counts only scheduled sessions. The read passes its declared closures to both merges, so no archived bar is served on them; `fearsignal archive-drop` removes such bars for trading-live, with a logged reason. |
| R5-2 | **Archived bars after a shorter pull's end were served** (critic, MAJOR). A mid-session pull archived provisional bars for day D; the documented after-close refresh ended at D−1, and the archive filled D back for every name, masking the caches-on-different-sessions refusal with 15:00 prices. The same rule could purge a delisted name's last bar. | Nothing is filled or served after the pull's last session, and a shorter pull never purges later archived bars. Bars of a session not closed plus 30 minutes when the pull started are never archived. |
| R5-3 | **The price-cache loader judged dates by adjusted close only** (MAJOR). The docs said both loaders drop a date with no usable bar; a closes-only holiday row made the read refuse, and before the sample it changed every statistic silently. | The loader keeps a date only if some name has a usable bar by the archive's rule. The price cache's usable bar is the fields the trading model reads (open, close, adjusted close), so a final bar lacking only high or low is the pull's. With R5-2, an archived provisional bar can no longer replace a final one. |
| R5-4 | **One corrected raw close or low in the November 2026 overlap stopped every live run and the read for good** (MAJOR). R4-5 kept raw prices strict; every live pull repeats the 2,142 overlap rows. | The split factor is the raw-close ratio most rows agree with; at least half must agree, on closes and on lows (another history refuses). Disagreeing rows are listed as corrected bars; model 1 reads raw prices only as low / close, so they change nothing. An isolated corrected adjusted print is listed and left out. |
| R5-5 | **The read's result and post-read counts lived only in the tracked outputs folder** (three finders and the critic, MAJOR). The declared in-place checkout deletes committed outputs: the re-read refused valid post-read firings and told the user to restore the log; trading-live crashed, or silently applied the pre-read tiers and logged firings in the wrong count. | The marker records each read's start (with its last countable signal and last data date) and its completion (file, SHA-256, a git-ignored copy beside the input copies, decision). Counts come from the marker as well as the read files. trading-live applies the latest completed read from `read.json` or its copy, and refuses if neither matches or the declaration is missing. The interim stops at the read's last data date. The how-to says where to commit the outputs. |
| R5-6 | **ignored untracked files were invisible to the clean-tree checks** (MAJOR). `.git/info/exclude`, `core.excludesFile`, a self-hiding `.gitignore` or the committed `*.py[cod]` rule could hide a shadow module the read would import. | `git ls-files --others` with no exclude option under all code paths; only bytecode caches, the install's metadata and `.DS_Store` are tolerated. The docs say the checks guard against drift and git's hiding, not deliberate tampering. |
| R5-7 | **R4-8's lock did not cover the log read** (three finders, MINOR). trading-live read the log before the lock, so two runs on caches a revision apart could both log a demotion. | live reads, checks, recomputes and appends under one lock (the engine run stays outside). A run whose cache is older than a logged firing of its count logs nothing. A two-thread test logs one line; the round-4 order logs two. |
| R5-8 | **An in-sample firing first logged after the end could count nowhere** (two finders, MINOR). If a revision kept the read's recomputation from reproducing it, it stood in neither the read nor the interim. | The read counts every logged firing on an in-sample event, whatever its `as_of`. The interim rule is unchanged, so nothing is applied twice. |
| R5-9 | **Archive fills took one dividend window per gap** (three findings, MINOR): fills on the far side of a revised ex-date inside a gap got the wrong factor, and fills at a pull's start clamped onto a window across a step, which the alignment then saw as two steps. | Fills take the median of their own dividend run (split at 0.01%, isolated corrected dates left out); inside a gap the archive's own factor places a fill on the later side when it can. Interior fills without a step are unchanged. |
| R5-10 | **The earnings merge ranked calls by file mtime** (MINOR). A restore that resets mtimes let a trial fetch supersede the real one and stamped the restore time. | Each saved call records its own `fetched_utc`; the merge orders by it, stops on an untimed call or a tie on a common symbol, and lists the calls used with their SHA-256. |
| R5-11 | **Hashes went through git's filters** (MINOR): a committed CRLF file was refused, and a clean filter could make an edit pass. | `git hash-object --no-filters` in both checks. |
| R5-12 | **The documented refresh pair split the caches right after the close** (two findings, MINOR). `fearsignal live` defaulted to today's UTC date, exclusive. | Both refreshes default to the day after the latest session whose close plus 30 minutes has passed (New York time, half days included); the docs and both error messages give `--end-exclusive D` for both. |
| R5-13 | **Docstrings and docs stated superseded behaviour** (MINOR): the calendar refusal, the interim rule, "display only" for bars model 2's read uses, the usage line, the overlap rule's optional fields. | Rewritten to match the code. L-11's spacing sentence is a historical record (R3-2 superseded it). |
| R5-14 | **The archive did not log purges of a served name's bars** (MINOR). | Every purge is logged with its dates and returned in `purged`. |

**Refuted.** The critic's claim that R4-5 silently relaxed model 1's
pre-registered loader: model 1's panel takes the prospective pull only
after the junction, so no pre-registered number depends on the step, and
the change was declared in round 4.

## Round 6: verification of the R5 fixes (e36f1b6)

**Method.** As round 5: three finder lenses (the round-5 code, docs and
regressions, an end-to-end adversary), skeptics on every finding (three
per MAJOR, one per MINOR), then a completeness critic. 29 agents. No
finding was refuted. Several were confirmed with their severity contested.

**Outcome.** 15 confirmed findings reduce to 10 defects (R6-1..R6-10), all
fixed before the lock. Every existing panel and backtest input is
byte-identical before and after (18 digests).

| id | finding | fix |
|---|---|---|
| R6-1 | **Revisions spanning several November-2026 overlap rows still stopped every live run and the read** (three lenses, MAJOR). Two adjacent corrected bars, an ex-date the vendor moved by two or more sessions, or one corrected bar beside a revised dividend's step (or on an edge row with one) gave more than one step, which refused. R5-4 tolerated corrected raw closes, but a corrected close moves the adjusted close with it. | Only the junction's constant enters the panel, so it is taken from the rows after the last step of the adjusted-close ratio, and every step is listed in `alignment_notes`. The alignment refuses only when no junction constant exists (those rows spread by more than 0.01%). The split-factor majority rule stays the same-history check. A trailing block on another basis (a split applied only to the latest rows) keeps the vendor's own junction return. Model 1's own prospective loader (`data.load_prospective_panel`) shares the rule, as it did R4-5's; no existing panel changes. |
| R6-2 | **Archive fills beyond a corrected first or last shared bar took that bar's ratio** (two findings, MINOR; a regression from R5-9). | A shared date whose raw close the pulls disagree on is a corrected print wherever it sits (`data.ratio_runs`' `corrected` mask): a dividend never moves the raw close. |
| R6-3 | **The archive docstring overstated step placement** (MINOR): with two archive ex-dates in one gap, fills between them stay on the earlier side. | Qualified in the docstring and PROSPECTIVE.md: the pulls cannot tell which of the two dividends was revised. |
| R6-4 | **An undeclared closure whose withdrawn placeholder the archive holds was read silently as a session** (MAJOR, rated MINOR by its three skeptics). R5-1 covered only declared closures. | `merge` reports every session it serves only from the archive. The read refuses a sample session that both caches serve only from the archive until it is declared `--closed` or `--held` (the exchange was open; the vendor dropped the session for every name), with a logged reason. |
| R6-5 | **The coverage floor counted names that left the market** (critic, MAJOR). 14 acquisitions or delistings in the sample would have stopped the read for good; a cash-deal target pinned flat also leaves model 1's eligible count early. | Exits are declared at the read (`--exited TICKER=DATE --exit-reason`), each checked to be the name's last usable bar in both datasets. A session's floor is 90% of the universe less earlier exits, never below 75%. The calendar's quarter rule and the coverage shares count exits the same way. Model 1's floor counts names with a usable bar. The archive's vendor-wide clause counts the names it held on the 10 archived sessions before a date. |
| R6-6 | **The refresh pair could still split** (two findings, MINOR): each command reads the clock when it starts, and the docs said a refresh right after the close covers that session. | `fearsignal refresh` pulls both caches with one end, read once. The docs, the refusal message and the test name say "30 minutes or more after the close". |
| R6-7 | **Two refusals were undocumented** (MINOR): an unreadable marker line, and a recorded read whose declaration no longer verifies. A torn marker line had no repair procedure. | Documented, with the repair. Marker and firings-log appends write every byte or raise; the read reads its start record back. Live's refusal names the cause. |
| R6-8 | **`decide()`'s docstring stated the wrong starting tier** (MINOR). | Rewritten to the read's rule: pre-read-count firings logged by the end or on in-sample events; not the interim. |
| R6-9 | **"Every demotion that counts is in the log" was false** (MINOR): the read logs nothing, nor does a run on an older cache. | Reworded: what live logs, what the read records in its result, and what a re-read recomputes. |
| R6-10 | **`git clean -x` or `-X` deletes data/raw**, against "no `git clean` touches it" (MINOR); and the LOG cited end-to-end results "(below)" that were not there (MINOR). | The docs qualify the clean and forbid `-x`/`-X` in the read's checkout. The LOG records the round-5 checks, and the harness is committed as `research/trading/e2e_prospective.py`. |

## Round 7: verification of the R6 fixes (9d393f7)

**Method.** As rounds 5 and 6, on the round-6 diff (21 agents). One finding
was refuted: model 1's loader accepting multi-step overlap revisions is
round 5's refuted item again (no pre-registered number of model 1 depends
on the overlap). No finding touches the read's statistics, a claim, a
threshold or the stated power.

**Outcome.** 12 confirmed findings reduce to 10 defects (R7-1..R7-10), all
fixed before the lock. Every existing panel and backtest input is
byte-identical (18 digests).

| id | finding | fix |
|---|---|---|
| R7-1 | **The undeclared-closure catch was overstated** (MINOR). Only a session that both caches serve only from the archive refuses; a closure on which either pull still serves a bar, even for one name, reads as a session and cannot be declared closed. | The docs say exactly that, and that the output's `data.archive_only_sessions` lists a one-cache date. The code stays: refusing there would leave no correct declaration. |
| R7-2 | **The exit-adjusted floor was worded "90% of the universe, less the exits"** (MINOR); the code is 90% of (the universe less the exits). | Reworded in PROSPECTIVE.md, TRADING.md, the module docstring, name_floor, calendar_covers and the refusal message. |
| R7-3 | **`archive._allowed`'s docstring stated the round-5 vendor-wide rule** (MINOR). | It states the names-held-before denominator. |
| R7-4 | **"A declared closure cannot remove a real session" was false for a session only the archive serves** (two findings; one rated MAJOR by its finder, MINOR by all three skeptics). A real session the vendor dropped for every name can be declared closed. | The docs: on such a session the read cannot tell a dropped session from a withdrawn placeholder, and the declaration, from the exchange's record, decides. The read records, for every declared or archive-only date, the names each archive holds and the trade bars that traded, in the refusal, the marker and the output. |
| R7-5 | **`trading-live` needs `fcntl` too** (MINOR): its log lock raised a bare ImportError off POSIX, and only the read was documented to need Linux or macOS. | A clear HoldoutLocked, and the docs say so. |
| R7-6 | **`check_exits` judged the price cache's last bar by adjusted close alone** (two findings, MINOR). | It uses the price cache's usable bar (open, close and adjusted close), `prospective.price_bars`. |
| R7-7 | **The torn-record refusals told the operator to restore data/raw from a backup** (MAJOR, MINOR, MAJOR), which the documented repair forbids: it drops later records and standing firings. | Each message names the line-level repair (the marker's: rebuild the record from `read_<time>.json` or its copy; the log's: delete an incomplete last line, else restore that one line) and forbids an older backup. The docs add the log's repair and say a backup is for a lost data/raw only. |
| R7-8 | **The interim 40-event spacing compared positions from two event sequences** (MINOR): live's logged index against the read's positions, which differ after a revision or an undeclared placeholder. | An interim demotion is placed in the read's sequence (the read's events, then today's post-sample events) by the event it fired on; its logged index is used only for a line with no event. |
| R7-9 | **TRADING.md said no overlap revision can stop the read** (MINOR); a ticker whose closes or lows disagree on at least half its overlap rows still refuses, by design (another history, or a basis that shifts, which would corrupt that name's model-1 features after the junction). | Stated. |
| R7-10 | **"Every firing is logged" remained** in TRADING.md and the module docstring (MINOR). | Reworded as PROSPECTIVE.md: what live logs, what an older-cache run and the read do not. |
