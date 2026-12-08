export const meta = {
  name: 'eval-fixes-a3',
  description: 'Build v3 addendum A3 (read interpretation), its OC scripts, read_companions.py and the F2 promotion-switch declaration in a scratch clone; verify adversarially; fix; recheck',
  phases: [
    { title: 'Build', detail: 'OC scripts (two tracks), read_companions.py, F2 switch declaration' },
    { title: 'Verify', detail: 'independent skeptics per track, distinct lenses' },
    { title: 'Fix', detail: 'apply confirmed defects, reject unfounded ones with reasons' },
    { title: 'Docs', detail: 'A3 text, RESULTS/README/PROTOCOL notes, OC README; verify and fix' },
    { title: 'Recheck', detail: 'whole-diff scope, tests, reproducibility, SHA, commit plan' },
  ],
}

const CLONE = args.clone
const AUDIT = args.audit
const SCR = args.scratch
const BASE = args.base
const PY = `cd ${CLONE} && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=${CLONE}/src /home/user/fear-signal/.venv/bin/python`
const OCDIR = 'research/v3/operating-characteristics/addendum_2026-12'

const CONTEXT = `
SHARED CONTEXT (binding for every agent in this workflow)
Project: a fear index for 134 AI stocks. Model 1 = frozen v3 HMM: per stock-day q_next = P(next-session low >= 3 own-sigma below the previous close); market M_pct and bands. v3 has ONE pre-registered prospective read on exactly the first 400 sessions after 2026-11-23 (ends near 2028-06-28): docs/PREREGISTRATION_v3.md (hypotheses table ~line 39, operating characteristics ~line 64, verdict mapping ~line 111, Addenda A1 and A2 from line 119: their format is the model for A3). The read's code is src/fearsignal (pipeline.py around lines 440-500 writes outputs/prospective/prospective_results.json; report.py; stats.py; evaluate.py). It is LOCKED (tree e448f96, pinned by model 2's and CW's locks): never edit it. A completed eval audit (${AUDIT}) checked whether every evaluation fits its problem (rare 3-sigma drops that land on the same days; fear in a few persistent episodes). Audit keys: synth.confirmed[] (id, title, problem, fix, channel, deadline, files_to_change), synth.rejected[] (with residual lines in their reasons), synth.do_not_change[], synth.what_is_right[], synth.plan[], gaps.gaps[] (completeness gaps, in order: 1 decision timing, 2 the alarm after firing (done), 3 v3's read has no universe-completeness check, 4 R-HVOL2 driver / RF episodes (not this batch), 5 F2's promotion switch), gaps.conflicts[] (C1..C7; their resolutions override the findings they mention; C2: read_companions.py is committed WITH A3, its SHA-256 recorded in A3). This workflow builds the A3 batch (plan step 8 plus F1(2), F6(B,C), F19(4), F20, gap 1 and gap 3 scope lines, the F5 and F18 residual lines, plan step 6's RESULTS/README/PROTOCOL notes, and gap 5's declaration in docs/LAYERS.md). The audit's scratch scripts under ${SCR}/evalaudit/*/ (f1-*, f6-*, f19-*, f20-*, dependence-rarity-m1, completeness, ...) may be read as references; committed code must be self-contained and must recompute every number it states.

Where you work: ONLY the scratch clone CLONE=${CLONE} (branch evalfix-a3, cloned from production at ${BASE}). The production repo /home/user/fear-signal is READ-ONLY: never write there; use git --no-optional-locks for any git read there. Leave your changes UNCOMMITTED in the clone (the operator commits). Python: \`${PY} ...\`; tests: \`${PY} -m pytest <files> -q -p no:cacheprovider\`. With PYTHONPATH set, fearsignal and pipeline.OUT resolve to the clone.

Data you may read (all pre-sample): the clone's own copies in CLONE/data/raw/: dev.parquet (2023-01-03..2025-12-31) and holdout.parquet (2025-12-01..2026-11-23) [date, ticker, adj_close, close, low]; trade_ohlcv.parquet cut at 2026-11-23 [date, open, high, low, close, adj_close, volume, ticker]; vxn_full.csv and vxn_dev.csv cut at 2026-11-23; earnings_calendar.json (use only report/target sessions on or before 2026-11-23). Committed files: outputs/v3/market_fear_v3_insample.csv, outputs/v3/stock_fear_v3_insample.csv.gz, outputs/reports/caveats.json, other committed outputs/v3/*, research/v3/**, docs/**, config/** (read-only). Every script you write must cut its inputs at 2026-11-23 and refuse (exit non-zero) if a row after that date reaches it.
Blind to live outcomes: never open, cat, grep, list the contents of, or load production's data/ directory, outputs/live/, outputs/trading/live/, outputs/trading/long/CW/paper/, or outputs/**/prospective* (in the clone or in production). Learn file formats from the code that writes them. Tests use synthetic fixtures under tmp_path only.

NEVER RUN THE READ. The v3 read is a single look. Never run any fearsignal CLI subcommand (no fearsignal prospective/download-prospective/v3 commands, nothing), never call any pipeline function that starts, records or attempts the prospective read or writes outputs/prospective/ or RUNLOG.md, even in the clone. Pure metric functions (e.g. stats.py, evaluate.py helpers, report.py's verdict logic) may be imported and called on synthetic or pre-sample data. No MCP tools, no network, no git push, no commits.

Never change: config/; src/fearsignal/; research/live/ (all of it); research/trading/** (all, including CW's files); tests/test_long_cw.py; docs/LIVE.md; docs/DAILY_MESSAGE.md; outputs/ except the output files your task names; any existing text of docs/PREREGISTRATION_v3.md (only the docs track appends A3 under the existing Addenda section). Touch only the files your task names.

Statistics rules: nothing computed on model-1 sessions after 2026-11-23; nothing fit or selected on sessions after 2026-11-27; never compute a v3 read statistic (Brier sums or BSS, calibration slopes, O/E by bin, within-day AUC) on prospective sessions. A3 changes no hypothesis, statistic, threshold, N = 400, verdict mapping or claim rule (no "inconclusive" category, no relabelling of P-H2b as descriptive, no extra pass condition): it says how results are read and written up, states operating characteristics by dependence, and declares reported-only lines. Monte Carlo work: fixed seeds, stated draw counts, Monte Carlo s.e. reported; deterministic JSON outputs (sorted keys, indent 1, trailing newline) so a rerun is byte-identical.

Docs style: plain, short sentences; every number is computed by committed code in this batch (cite script and output key), quoted from a committed file (cite path:line), or labelled "audit estimate (2026-12-05)". Never restate a number you did not check. Never rewrite pre-registered text.
`

const BUILD = {
  type: 'object',
  properties: {
    track: { type: 'string' },
    files_changed: { type: 'array', items: { type: 'string' } },
    summary: { type: 'string' },
    key_numbers: { type: 'string' },
    tests_run: { type: 'string' },
    open_issues: { type: 'array', items: { type: 'string' } },
  },
  required: ['track', 'files_changed', 'summary', 'key_numbers', 'tests_run', 'open_issues'],
}

const VERIFY = {
  type: 'object',
  properties: {
    track: { type: 'string' },
    lens: { type: 'string' },
    defects: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          file: { type: 'string' },
          severity: { type: 'string', enum: ['blocker', 'major', 'minor'] },
          problem: { type: 'string' },
          evidence: { type: 'string' },
          fix: { type: 'string' },
        },
        required: ['id', 'file', 'severity', 'problem', 'evidence', 'fix'],
      },
    },
    checked: { type: 'string' },
    verdict: { type: 'string', enum: ['ship', 'ship-after-fixes', 'do-not-ship'] },
  },
  required: ['track', 'lens', 'defects', 'checked', 'verdict'],
}

const FIX = {
  type: 'object',
  properties: {
    track: { type: 'string' },
    applied: { type: 'array', items: { type: 'string' } },
    rejected: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, reason: { type: 'string' } }, required: ['id', 'reason'] } },
    tests_run: { type: 'string' },
    files_changed: { type: 'array', items: { type: 'string' } },
    final_numbers: { type: 'string' },
  },
  required: ['track', 'applied', 'rejected', 'tests_run', 'files_changed', 'final_numbers'],
}

const RECHECK = {
  type: 'object',
  properties: {
    ok: { type: 'boolean' },
    diff_files: { type: 'array', items: { type: 'string' } },
    forbidden_touched: { type: 'array', items: { type: 'string' } },
    tests: { type: 'string' },
    reproducible: { type: 'string' },
    read_companions_sha256: { type: 'string' },
    sha_in_a3_matches: { type: 'boolean' },
    cross_issues: { type: 'array', items: { type: 'object', properties: { file: { type: 'string' }, problem: { type: 'string' }, fixed: { type: 'boolean' } }, required: ['file', 'problem', 'fixed'] } },
    commit_plan: { type: 'array', items: { type: 'object', properties: { title: { type: 'string' }, files: { type: 'array', items: { type: 'string' } }, body: { type: 'string' } }, required: ['title', 'files', 'body'] } },
    notes: { type: 'string' },
  },
  required: ['ok', 'diff_files', 'forbidden_touched', 'tests', 'reproducible', 'read_companions_sha256', 'sha_in_a3_matches', 'cross_issues', 'commit_plan', 'notes'],
}

const TA1 = `TASK TA1 (new OC code for P-H2; audit F1 fix (1)(a) and (1)(c)): P-H2's operating characteristics by dependence, and the shock-day and episode rules.
Files you may create: ${OCDIR}/oc_h2_episodes.py, ${OCDIR}/oc_h2_episodes.json, ${OCDIR}/rules_h2.py, ${OCDIR}/rules_h2.json, tests/test_oc_addendum_h2.py. Nothing else (another track writes other files in the same directory; the docs track writes its README).
Read first: audit F1 in full (synth.confirmed id F1), its scratch scripts (${SCR}/evalaudit/f1-*/, dependence-rarity-m1/), docs/PREREGISTRATION_v3.md (P-H2's exact statistic, threshold and operating-characteristics text; A1 and its mask; A2), and the code that computes P-H2 in the read (src/fearsignal: find the calibration slope and BSS functions and the day clustering). Requirements:
1. oc_h2_episodes.py: a whole-day stationary bootstrap of the in-sample stock-day panel (outputs/v3/stock_fear_v3_insample.csv.gz; align q_next on day d with x on the next session exactly as the read does) at N = 400 sessions, with q rescaled so that its true calibration slope is b, for b in {1.0, 0.9, 0.8, 0.7} (and 1.25 if cheap). Compute P(pass) for P-H2's registered rule (pooled slope in its band AND BSS > 0, exactly as registered; reuse the read's own functions for the slope and BSS where possible, without touching src). Mean block 20 sessions, block 60 as sensitivity; state the draw count and seed; report Monte Carlo s.e. Give the OC as a RANGE BY DEPENDENCE, for a pass and a fail alike: (i) a 2026-like regime (calibrate the slope estimate's sd; the audit found about 0.09 and P(pass) about 0.97/0.5/0.13 at b = 1.0/0.8/0.7); (ii) with one episode the size of April 2025 in the 400 sessions (audit: sd 0.20-0.22; P(pass) about 0.68/0.41/0.26-0.30); (iii) a table conditioned on one declared composition count (for example the number of days with >= 50% of names at x >= 3; choose and state the count). Report every disagreement with the audit and its cause; never force agreement.
2. rules_h2.py: choose, on in-sample data only, ONE exact shock-day rule (e.g. a day with at least K names at x >= 3, or a share) and ONE episode rule (shock days at most m sessions apart form one episode), name the source file each is computed from and whether A1's mask applies, and write rules_h2.json with the rule text, the in-sample counts (shock days, severe days, episodes) and why the thresholds were chosen (no outcome of the prospective sample can be used). These rules feed read_companions.py's leave-one-episode-out and shock-day lines (another track; keep the rule a pure function another script can import from this file, or duplicate exactly with a test asserting equality).
3. Tests (tests/test_oc_addendum_h2.py): the scripts refuse a row after 2026-11-23; the rule functions on a synthetic panel give the expected shock days and episodes; the JSON outputs are deterministic (rerun with a tiny draw count into tmp_path gives identical bytes).
Run the scripts for real (they read only allowed files) to write the two JSON outputs. Keep the runtime of oc_h2_episodes.py reasonable (minutes, not hours; choose the draw count to make the Monte Carlo s.e. below 0.01 on P(pass) and say what it is). Return the key numbers with the audit's beside them.`

const TA2 = `TASK TA2 (new OC code for the rest of the family and the timing gap; audit F20 fix (1), (2), (4), (5), and completeness gap 1).
Files you may create: ${OCDIR}/oc_family.py, ${OCDIR}/oc_family.json, ${OCDIR}/timing_g1.py, ${OCDIR}/timing_g1.json, tests/test_oc_addendum_family.py. Nothing else.
Read first: audit F20 in full and completeness gap 1 (gaps.gaps[0]); their scratch scripts (${SCR}/evalaudit/f20-*, F20-*, completeness/); docs/PREREGISTRATION_v3.md (P-H2b, P-H4, P-H5, P-H6, P-H1b, P-F5 as registered); src/fearsignal/report.py (around lines 41-42: the dev reference v2's rule reads) and src/fearsignal/stats.py (the HAR/Newey-West code, including the rectangular 4-lag kernel at about lines 88-91 and the Bartlett fallback).
1. oc_family.py: simulated false-claim rates (the probability of a claim under no effect), calibrated only on sessions through 2026-11-23, at N = 400 with day-level dependence, for: P-H2b (the audit: P(claimed | no edge) about 0.5 because the rule is 'claimed if > 0'; also give the interval-based reading: P(lower bound > 0 | no edge)); P-H4 (its real size: about 8.7% analytically and 6.3-8.1% simulated per the audit; also the size of the rectangular-4-lag robustness line, with the Bartlett fallback when the rectangular variance is not positive); P-H5 (the coupling bias with simulated rates for each sign of the true slope; resolve the reference as F20(1) says: 'dev' means the stored 20-day slope (-0.00484, 1B t -0.33) as v2's rule reads it (report.py:41-42; verify these numbers in committed files); the +0.00137 estimation-window slope is tier C and not a reference). Mark P-H1b and P-F5 'not simulated, nominal'. Write one family table into oc_family.json: per test, its registered claim rule, the simulated false-claim rate with Monte Carlo s.e. and the data model, or 'not simulated, nominal'.
2. timing_g1.py (gap 1, reported only): on in-sample data (trade_ohlcv.parquet's opens, cut at 2026-11-23, with v3's x and sigma from the in-sample stock file or recomputed exactly as the features code defines them), measure how much of a 3-sigma drop is already in place at the next session's open: for stock-days with x >= 3, the share whose open is already at least 3 own-sigma below the previous close, and the median share of the close-to-low drop that happened overnight; split by composition (days with >= 10 names at x >= 3 versus days with 1-2 names). State n, the window and the definitions. This supports one A3 scope line: a pass shows q forecasts drops measured from the previous close; it does not show that acting at the open avoids them.
3. Tests: refusal of rows after 2026-11-23; the coupling and size simulations on a tiny synthetic panel run and are deterministic; timing_g1's definitions on a 3-row synthetic example.
Run the scripts for real to write the two JSON outputs. Fixed seeds, Monte Carlo s.e. below 0.01 where feasible, runtime in minutes. Return the family table and the timing numbers, each with the audit's figure beside it where one exists.`

const TB = `TASK TB (new reported-only post-read script; audit F1 fix (2), F6 fix (C), F19 fix (4), F20 fix (7), completeness gap 3; conflict C2): research/v3/read_companions.py.
Files you may create: research/v3/read_companions.py, research/v3/read_companions_reference.json (pre-sample reference values), tests/test_read_companions.py. Nothing else. You may import (read-only) the rule functions TA1 writes in ${OCDIR}/rules_h2.py once they exist; until then, define the shock-day and episode rules as parameters and say in open_issues that they must match rules_h2.py (the recheck will align them).
Read first: audit F1, F6, F19, F20 and gaps.gaps[2] (universe completeness) in full; conflict C2; src/fearsignal/pipeline.py around 440-500 (what the read writes, its inputs, its own pull, RUNLOG.md), report.py, stats.py, evaluate.py (read-only).
Requirements:
1. Two modes. "reference" mode runs now on pre-sample inputs only (the committed in-sample files, cut at 2026-11-23) and writes research/v3/read_companions_reference.json deterministically: the reference values each post-read line will be compared against (F1(1)(d), F6(C): within-day AUC of q and of the |x| EWMA (define the EWMA exactly as the read's comparator does; find it in src) with their paired difference; the top 5's stated vs realized rate and the EWMA's top 5; observed over forecast at q >= 0.10 and for quiet-day standouts; the Brier gain split into day-level and within-day parts against the day-mean-q reference; each line split by day-mean q above/below its 2023-07..2026-11-23 median; SB(20) with 2000 resamples and block 60 as sensitivity; F19(4)'s product baselines (the band table, persistence and climatology for the band probabilities and P(acute or worse); RPS, Brier, pinball and interval score) with strata defined at the origin only and episode counts). "post" mode runs once after the read: it REFUSES unless outputs/prospective/prospective_results.json exists (confirm the exact path from pipeline.py), first reproduces the read's registered numbers (P-H2's pooled slope and BSS at least; P-H2b, P-H4, P-H5 inputs as available) within 1e-12 from the read's own inputs and refuses on a mismatch, then writes its own output file (choose a path outside outputs/prospective/, e.g. outputs/v3/read_companions_post.json) with: 5- and 20-session block-clustered s.e. with cluster counts; whole-day SB(20) and SB(60) intervals for the pooled, within-day and between-day slopes and the BSS, labelled descriptive; slope and BSS leaving out each declared episode and each 5-, 10- and 20-session block; reliability by origin-defined strata; the share of the Brier gain from the top 5 and top 10 days; counts of shock days, severe days and episodes; the F6(C) lines; the F19(4) product lines (stated in advance as unable to validate the products); F20(7): the verdicts applied mechanically with F20(1)'s P-H5 reference, P-H2b's BSS with one SB(20) interval and a signed episode-window decomposition, the P-H6 table (episode rule: days with M_pct >= 2 at most 5 sessions apart on the full calendar; a sample episode starts on or after 2026-11-24; runs continuing from the 2026-11-05 and 2026-11-20 alerts are listed but not counted; n episodes, k of n first alert days with VXN >= 24.67 with a Clopper-Pearson interval, the base rate b and P(Bin(n, b) >= k), leads and lags), P-H4's rectangular-kernel t; gap 3: a universe-completeness report (for each of the 134 universe names, the number of sample sessions with a usable bar in the read's pull; names missing any session; sessions with fewer than all names), descriptive only. Optionally one declared coupled-null P-H5 p, which can neither create nor remove a claim. It never changes a verdict.
2. It never runs or attempts the read, never writes under outputs/prospective/, never edits RUNLOG.md, and imports src/fearsignal read-only. Its docstring states all this and that its SHA-256 is recorded in A3 (any later edit is a dated, disclosed addendum).
3. Tests (synthetic only): post mode refuses without the results file and on a reproduction mismatch; reference mode refuses rows after 2026-11-23 and is deterministic; the P-H6 episode rule handles the continuing-run exclusion; the completeness report counts missing names on a synthetic panel; the Clopper-Pearson and binomial tail values match scipy.
Run reference mode for real to write research/v3/read_companions_reference.json. Return the reference values, the post-mode output schema, and the test tail.`

const TD = `TASK TD (docs/LAYERS.md declaration plus a pre-sample measurement; audit completeness gap 5, the open item "what F2's promotion switches").
Files you may change: docs/LAYERS.md (only: add a dated declaration right after the open item "Open item: what F2's promotion switches (audit completeness gap 5)", and add one line to that open item saying it is answered by the declaration below; change nothing else), research/layers_diag/f2_switch_size.py (new), outputs/layers_diag/f2_switch_size.json (new), tests/test_f2_switch_size.py (new).
Read first: gaps.gaps[4]; docs/LAYERS.md in full (F2's spec and promotion rule around lines 194-222; the open item; What counts; the known limits); config/layer_earnings_f2.json (read-only); research/live/layers.py and fit_layers.py (read-only: how q_F2 is formed from q_v3 and p_E on reaction sessions); research/live/guard.py (read-only: how the count's model mean and its analog range and the alarm use q); docs/LIVE.md (read-only: lines 298-300, a new version is judged on sessions after its own freeze).
1. f2_switch_size.py, pre-sample only (target sessions through 2026-11-23; earnings dates from CLONE/data/raw/earnings_calendar.json as fit_layers.py reads them, cut at 2026-11-23): replay q_F2 on pre-sample days exactly as the layer forms it, and report how large a switch would be: the distribution of daily sum(q_F2) - sum(q_v3) (all days, report days, the 10 heaviest report days with their dates and counts), and how often the count's analog window (the similar-days set guard.py uses for the count range) would change if keyed on q_F2 instead of q_v3 (if guard.py's construction cannot be replayed without live files, say exactly what was measured instead). Deterministic JSON.
2. The declaration (dated 2026-12-05, designed on pre-sample days only, before any F2 read statistic exists): which outputs take q_F2 (the at-risk list, the count's model mean and its analog range, the count flag, the 9-in-20 alarm, the extra scores) and from which session; the count range's analog basis (v3's days rescaled, or q_F2 replayed on pre-sample days: choose one and say why from the measurement); how the alarm restarts (a new alarm counted from the promoted version's freeze, consistent with docs/LIVE.md's 'a new model version gets its own alarm'); which prospective test, on which sample, the promoted version faces; the measured switch size. It adds no condition to the promotion rule (lines 205-207), changes no spec, sample, threshold or pinned code, and the read and its promote flag (research/live/layers.py:749) stay as declared.
3. Tests: the replay refuses targets after 2026-11-23; on a synthetic calendar and panel it reproduces q_F2 = the layer's formula; determinism.
Return the measurement, the declaration text, and the test tail.`

function TC(rs) {
  return `TASK TC (docs; runs after the OC, companion and LAYERS tracks): addendum A3 and the doc notes.
Files you may change: docs/PREREGISTRATION_v3.md (APPEND ONLY: a new "**A3. ...**" block, or a short dated A3 section, inside the existing "## Addenda" section after A2 and its revisions, in A1/A2's style; no existing line may change), docs/RESULTS.md (a dated note at the 2026 verdict), README.md (line 13's q_next row may gain a short qualifier or a footnote line; keep the table valid), research/v3/overfitting-protocol/PROTOCOL.md (a dated note), ${OCDIR}/README.md (new: lists every script and output in the directory, inputs, seeds, draw counts, runtime, and how to rerun).
A previous TC attempt was interrupted on 2026-12-05 and left a partial, unverified draft in these files (git -C ${CLONE} diff ${BASE} -- docs/PREREGISTRATION_v3.md docs/RESULTS.md README.md research/v3/overfitting-protocol/PROTOCOL.md; the OC README may be missing). Treat it as a draft, not as checked work: read it line by line against this brief and the tracks' final files, keep what is right, correct what is wrong or stale (its "When" bullet still says 8 sessions and a commit before the 2026-12-07 open), and finish what is missing. docs/LAYERS.md's changes are TD's: leave them.
What the other tracks built (read their files in the clone; these are their final reports):
${rs.map(r => JSON.stringify(r).slice(0, 5000)).join('\n')}
A3 content (read audit F1, F6, F19, F20, F5 and F18 (rejected, residual lines), gaps 1 and 3, conflict C2, synth.do_not_change; apply them exactly):
- Header line in A1/A2's form: before the read; no hypothesis, statistic, threshold, N or verdict mapping changes. Say it was written after the sample's first sessions had traded and list them. The work paused on 2026-12-05 and resumed on the evening of 2026-12-07; the operator commits A3 before 2026-12-08 09:30 New York, so they are 2026-11-24, 11-25, 11-27, 11-30, 12-01, 12-02, 12-03, 12-04 and 12-07 (9 sessions; check them with the exchange calendar code in src/fearsignal/trading/calendar.py or research/live/livecal.py, read-only). If the commit slips past 2026-12-08 09:30 New York, the operator adds the later sessions before committing. Say plainly who saw what: the eval audit and every agent that built A3 were blind to live outcomes and opened none of them; the daily messages had shown the operator each session's own outcomes, one session at a time and never aggregated (under docs/DAILY_MESSAGE.md's rules); nothing in A3 was chosen from them; A3 was motivated by in-sample and 2026-holdout evidence only. Cite the audit's committed record as research/evals/audit_2026-12-05/result.json: production committed it (46d5490) after this clone's base, so it is not in the clone; it is byte-identical to AUDIT (sha256 cdedec041c6ccad756f4c7c83ae1fc0440bce41d7b768b9841fda35e8220dfa7; check with sha256sum on production's copy, read-only).
- F1: P-H2's OC as a range by dependence, for a pass and a fail (from oc_h2_episodes.json, cite keys); the A2-style wording (a pass is written 'pooled slope X in [0.8, 1.25] and BSS > 0', always beside the within-day and between-day slopes, never 'calibrated' alone; a fail is written 'pooled slope X outside the band' or 'BSS <= 0'; no 'inconclusive' category; no outcome changes v3 except through a dev-only investigation under docs/V3.md); the shock-day rule and the episode rule (from rules_h2.json); the post-read lines with their in-sample reference values (research/v3/read_companions_reference.json).
- F6(B): a P-H2 or P-H2b pass certifies pooled and day-level calibration, and that q is better scaled than the |x| EWMA; it does not certify per-name probabilities or the within-day ranking.
- F20 (1)-(6): the P-H5 reference resolved (not redefined), with the coupling bias, hindsight note and the close-to-close no-cost note; P-H2b's printing rule ('point estimate above zero; P(claimed | no edge) about <oc_family value>', with its interval; evidence of an edge only if the interval's lower bound is above 0); P-H6 stays descriptive with the frozen episode rule and its printing rule; P-H4's real size and the rectangular-kernel robustness line with its write-up rule ('claimed by the registered rule; not robust to the 5-day overlap' if that line's p >= 0.05); the family table (from oc_family.json; P-H1b and P-F5 'not simulated, nominal'); neither P-H5 nor P-H6 tells whether acute fear calls for de-risking or buying (point to RF1/SR1 in research/trading/PROSPECTIVE.md and CW's read; no model-1 tradability layer).
- F19(4): scope: the read's labels do not cover the band probabilities, P(acute or worse), P(calm within 5), the count range, the vol range or the action sheet's band line; read_companions.py's product lines are declared now as unable to validate them.
- Gap 1: the decision-timing scope line, with timing_g1.json's numbers.
- Gap 3: the universe-completeness report in read_companions.py, descriptive, printed beside the verdicts; the read's code is unchanged.
- F5 residual: one line that the 2028 labels do not mean 'beyond VXN or listed option IV' (H_VOL1 and R-HVOL2 ask that question).
- F18 residual: a short dated note on the rerun procedure (the read is deterministic; a second read needs a logged reason in outputs/prospective/RUNLOG.md, as the sample line says).
- research/v3/read_companions.py's SHA-256 (compute it with sha256sum in the clone; the recheck will recompute it), and the paths of the OC scripts and outputs; any later edit of read_companions.py is a dated, disclosed addendum.
RESULTS.md and README.md: the F6(B) narrowing. PROTOCOL.md: the daily-mean Brier has little power for within-day changes (cite the C3 figures the audit gives for F6 (pooled t +0.66, log loss t +1.65; fold C +4.65) after checking them in research/v3/overfitting-protocol/ files, else label them audit estimates), so a future within-day candidate must name a within-day statistic when it is declared.
Return the A3 text, the other notes, every number with its source, and the SHA you recorded.`
}

const LENSES = {
  TA1: [
    'statistics: rerun the scripts yourself; check the bootstrap is whole-day (all names of a resampled day move together), that q is rescaled correctly to a true slope b (verify by fitting the slope on a large simulated sample), that P(pass) uses the registered rule exactly as src/fearsignal computes it (slope band AND BSS > 0, same clustering), that the episode-size scenario is constructed sensibly, the Monte Carlo s.e. and determinism; recompute two OC cells independently with your own code.',
    'rules and fit: check the shock-day and episode rules are exact, chosen on in-sample data only, name their source and A1 mask status, and are importable; check no input after 2026-11-23 can reach the scripts; check nothing outside the allowed files changed (git -C CLONE status --porcelain; git diff ' + BASE + '); check every disagreement with the audit is explained, not hidden.' ],
  TA2: [
    'statistics: rerun; check each simulated null really has no effect while keeping the day-level dependence and the coupling F20(1) describes; check P-H4 size uses the registered statistic and kernel as src/fearsignal/stats.py does and that the rectangular-kernel line falls back to Bartlett correctly; check P-H5\'s dev reference numbers against committed files; check timing_g1\'s alignment of opens, previous closes and sigma with the features code; recompute one rate and one timing figure independently.',
    'rules and scope: inputs cut at 2026-11-23, refusal tested, determinism, allowed files only, the family table marks P-H1b and P-F5 not simulated, every audit disagreement explained, and the timing result stated in a way that supports only a scope line (no trading claim).' ],
  TB: [
    'correctness: run the tests; try to break post mode (missing results file, a results file whose numbers the inputs do not reproduce, a sample with a missing name, an episode continuing from 2026-11-20, a day with all names hit); check reference mode\'s numbers against your own recomputation of two lines; check the EWMA comparator matches the read\'s definition in src; check it can never write under outputs/prospective or touch RUNLOG.md, and never starts the read.',
    'faithfulness: compare every line with audit F1(2), F6(C), F19(4), F20(7) and gap 3; check the P-H6 rules (start on or after 2026-11-24, continuing runs listed not counted, VXN 24.67, Clopper-Pearson, base rate), that nothing can change a verdict, that the rules match rules_h2.py if it exists, that the docstring states the SHA-256/addendum rule, and that only allowed files changed.' ],
  TD: [
    'correctness and rules (one combined lens): rerun the measurement and check q_F2\'s replay against layers.py/fit_layers.py\'s formula and spec values; check every target is on or before 2026-11-23; check the declaration answers each element of the open item, is consistent with docs/LIVE.md (new version, own alarm, judged after its own freeze) and LAYERS.md lines 205-207 and layers.py:749, adds no promotion condition, and changes no other LAYERS.md text (git diff); check the analog-window measurement is honest about what could be replayed.' ],
  TC: [
    'accuracy: check every number and citation in A3 and the notes against the OC outputs, read_companions_reference.json, committed files and the audit; check the A3 wording matches F1(b), F6(B), F20(1)-(6), F19(4), the gap 1 and gap 3 lines and the F5/F18 residuals; check the listed traded sessions against the exchange calendar code (for a commit before 2026-12-08 09:30 New York they are the 9 sessions 2026-11-24..2026-12-07) and that A3 says who saw what (the audit and A3\'s agents blind; the operator saw single-session daily lines, never aggregated; nothing in A3 chosen from them); research/evals/audit_2026-12-05/result.json exists only in production (read-only, committed after the clone\'s base) and is byte-identical to the audit file, so citing it is correct; check the recorded SHA-256 equals sha256sum research/v3/read_companions.py. Part of the text came from an interrupted earlier attempt: check all of it, not only what the latest builder says it changed.',
    'pre-registration integrity: confirm no existing line of docs/PREREGISTRATION_v3.md changed (git diff ' + BASE + ' -- docs/PREREGISTRATION_v3.md shows only added lines inside the Addenda section); that A3 changes no hypothesis, statistic, threshold, N, verdict mapping or claim rule and adds no inconclusive category or pass condition; that it never invites a second read or an interim look; that README.md\'s table still renders; that the notes are plain and unambiguous. Part of the text came from an interrupted earlier attempt: check all of it.' ],
}

function verifyPrompt(key, built, lens) {
  return `${CONTEXT}
You are an adversarial verifier for track ${key}. Your lens: ${lens}
The builder's report: ${JSON.stringify(built).slice(0, 9000)}
Inspect the clone's current files and the diff (git -C ${CLONE} diff ${BASE}; new files via git -C ${CLONE} status --porcelain). Do not edit any file (you may write scratch scripts under ${SCR}/a3verify-${key}/ only). Report only real defects, each with concrete evidence (a command and its output, or file:line); default to reporting when a requirement is unmet. Severity: blocker = wrong number or behaviour, a broken rule or lock, anything that touches the read or prospective files; major = a missed requirement or a misleading statement; minor = wording or style.`
}

function fixPrompt(key, built, defects) {
  return `${CONTEXT}
You are the fixer for track ${key}. Builder's report: ${JSON.stringify(built).slice(0, 6000)}
Verifier defects (all of them): ${JSON.stringify(defects).slice(0, 24000)}
For each defect: check it against the files yourself. If real, fix it within the track's allowed files and rerun what it affects (scripts that write outputs: rerun them so outputs match the code; tests). If not real, reject it with a concrete reason. Keep every output deterministic. Return what you applied, what you rejected and why, the tests you ran with their tails, the files changed, and the final key numbers.`
}

async function track(key, prompt) {
  const built = await agent(`${CONTEXT}\n${prompt}`, { label: `build:${key}`, phase: 'Build', schema: BUILD })
  if (!built) return { key, built: null, votes: [], fix: null }
  const votes = (await parallel(LENSES[key].map((lens, i) => () =>
    agent(verifyPrompt(key, built, lens), { label: `verify:${key}:${i + 1}`, phase: 'Verify', schema: VERIFY })))).filter(Boolean)
  const defects = votes.flatMap(v => v.defects.map(d => ({ ...d, lens: v.lens.slice(0, 60) })))
  log(`${key}: ${defects.length} defects reported (${defects.filter(d => d.severity === 'blocker').length} blockers)`)
  const fix = defects.length
    ? await agent(fixPrompt(key, built, defects), { label: `fix:${key}`, phase: 'Fix', schema: FIX })
    : { track: key, applied: [], rejected: [], tests_run: 'no defects', files_changed: [], final_numbers: built.key_numbers }
  return { key, built, votes, fix }
}

phase('Build')
const first = await parallel([
  () => track('TA1', TA1),
  () => track('TA2', TA2),
  () => track('TB', TB),
  () => track('TD', TD),
])
const done = first.filter(Boolean)
const missing = ['TA1', 'TA2', 'TB', 'TD'].filter(k => !done.find(r => r && r.key === k && r.built))
if (missing.length) log(`tracks without a build result: ${missing.join(', ')}`)

phase('Docs')
const summaries = done.map(r => ({ track: r.key, built: r.built && { files: r.built.files_changed, summary: r.built.summary.slice(0, 2500), key_numbers: r.built.key_numbers.slice(0, 2500) }, fix: r.fix && { applied: r.fix.applied.map(a => a.slice(0, 300)), final_numbers: (r.fix.final_numbers || '').slice(0, 2500) } }))
const tc = await track('TC', TC(summaries))

phase('Recheck')
const recheck = await agent(`${CONTEXT}
You are the final rechecker of the whole A3 batch in the clone. Tracks and their results: ${JSON.stringify([...summaries, { track: 'TC', built: tc.built && { files: tc.built.files_changed, summary: tc.built.summary.slice(0, 3000) }, fix: tc.fix && { applied: tc.fix.applied.map(a => a.slice(0, 300)) } }]).slice(0, 30000)}
Do all of this, fixing small cross-track inconsistencies yourself within the batch's files (say what you changed):
1. Scope: list every changed or new file (git -C ${CLONE} status --porcelain; git diff --stat ${BASE}). Anything outside: ${OCDIR}/**, research/v3/read_companions.py, research/v3/read_companions_reference.json, tests/test_oc_addendum_h2.py, tests/test_oc_addendum_family.py, tests/test_read_companions.py, tests/test_f2_switch_size.py, research/layers_diag/f2_switch_size.py, outputs/layers_diag/f2_switch_size.json, docs/LAYERS.md, docs/PREREGISTRATION_v3.md (added lines only, inside Addenda), docs/RESULTS.md, README.md, research/v3/overfitting-protocol/PROTOCOL.md, is a forbidden touch: revert it and report it. Confirm nothing exists under outputs/prospective in the clone's diff and RUNLOG.md is untouched. Delete bytecode caches you or others created (never under data/).
2. Consistency: rules_h2.py's rules equal what read_companions.py uses (import or tested equality); every A3 number equals its source output key; the LAYERS.md declaration's numbers equal f2_switch_size.json.
3. Reproducibility: rerun every script that writes an output (OC scripts, read_companions.py reference mode, f2_switch_size.py) into a scratch copy under ${SCR}/a3recheck/ and compare bytes with the committed outputs; report each result. If a full rerun takes over 30 minutes, rerun with the scripts' own reduced-draw test mode and say so.
4. Tests: run all new test files plus tests/test_reports.py, tests/test_action_sheet.py, tests/test_alarm.py and any existing test file that imports a changed module; give pass counts and tails.
5. SHA: sha256sum research/v3/read_companions.py; it must equal the value recorded in A3. If it differs, update ONLY that value in A3 and report it.
5b. Dates and citations: A3 lists the 9 traded sessions 2026-11-24..2026-12-07 (check with the calendar code) and says who saw what; every path A3 and the notes cite exists in the clone or, for research/evals/audit_2026-12-05/result.json, in production (read-only; byte-identical to AUDIT).
6. Commit plan: 3-5 logical commits (e.g. OC scripts and outputs; read_companions and its reference; the F2 switch measurement and LAYERS.md declaration; A3 and the doc notes last, since A3 records the companion's SHA and cites the outputs), each with a title and a plain body (no attribution lines). 
Return ok=true only if no forbidden file is touched, tests pass, outputs reproduce and the SHA matches.`, { label: 'recheck', phase: 'Recheck', schema: RECHECK })

return { tracks: done, tc, recheck }
