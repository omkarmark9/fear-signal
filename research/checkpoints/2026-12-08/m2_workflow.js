export const meta = {
  name: 'eval-fixes-m2',
  description: 'Build model 2 batch M2 in a scratch clone (p21_companions.py with pins, monitor_oc_2026.py, nd_firing_basket.py, F22 docs, Amendment 4 text); verify adversarially; fix; recheck',
  phases: [
    { title: 'Build', detail: 'p21 companions, monitor and label OC, ND firing basket, F22 docs' },
    { title: 'Verify', detail: 'independent skeptics per track, distinct lenses' },
    { title: 'Fix', detail: 'apply confirmed defects, reject unfounded ones with reasons' },
    { title: 'Amendment', detail: 'Amendment 4 text, logged reason, daily-message notes; verify and fix' },
    { title: 'Recheck', detail: 'whole-diff scope, locks, tests, reproducibility, pins, commit plan' },
  ],
}

const CLONE = args.clone
const SCR = args.scratch
const BASE = args.base
const PY = `cd ${CLONE} && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=${CLONE}/src /home/user/fear-signal/.venv/bin/python`

const CONTEXT = `
SHARED CONTEXT (binding for every agent in this workflow)
Project: a fear index for 134 AI stocks. Model 1 is the frozen v3 HMM (per stock-day q_next, market M_pct and bands). Model 2 is the trading advice built on it: family SR (Tier 0, display only), family ND (idiosyncratic news-shock drift, bearish information; Tier 1 pilot; research/trading/candidates.md:106+) and the RF overlay (off). Model 2 has ONE pre-registered prospective read: research/trading/PROSPECTIVE.md. Sample: 400 sessions, 2026-11-30..2028-07-03 (PROSPECTIVE.md:26-28). P2-1 is ND1's hedged per-event excess, decided on the calendar-time gate series with an SB(20) s.e.; its per-event line uses CR1 by 5-session episode (Hypotheses, ~349-372). Consequences at ~373-424 (a P2-1 claim moves ND to Tier 2). Live monitors at ~504-600 (sequential guard ~562-565, demotions ~566-570, OC table ~578-586 and the sentence at ~586). Amendments 1-3 from line 601: their format is the model for Amendment 4. Model 2's code is src/fearsignal (tree e448f96512dda7d6558e7baed4d9671914c0a3ca), LOCKED and pinned by model 2's and CW's locks: never edit it. research/trading/p22_companions.py (Amendment 1) and research/trading/read_sensitivity.py with config/read_sensitivity_pins.json (Amendment 2) are the models for a reported-only, pinned, post-read script. research/trading/monitor_oc.py wrote the monitors' OC (outputs/trading/monitor_oc.json).
The eval audit: research/evals/audit_2026-12-05/result.json (committed). It checked every evaluation against its problem (rare events that cluster in a few persistent episodes; few trades). Keys: synth.confirmed[] (id, title, problem, fix, channel, deadline, files_to_change), synth.rejected[] (residual lines in their reasons), synth.do_not_change[], synth.what_is_right[], synth.plan[] (steps 7 and 9 are this batch), gaps.conflicts[] (C1..C7; their resolutions override the findings they mention: C4 overrides F12's 'not robust to the weighting' label; C6 overrides F13 (iii)(a)'s printing). This workflow builds batch M2: F11 (A, B, D, E), F12, F13, F22, F21's residual line, P2-1/ND1's episode-influence line (F1 fix (3)), and the ND firing-basket helper (docs/DAILY_MESSAGE.md, Open items, item 3). The audit's scratch folders under ${SCR}/evalaudit/ (F11-skeptic, f11-fix-skeptic, f12-skeptic, f12-fix-skeptic, f12-skeptic-handled, f13-skeptic, f13-fix-skeptic, F22-skeptic-handled, skeptic-F22, f22-fix-skeptic, f21-*, m2-dependence, m2-metricfit, m2-power, model2) may be read as references; committed code must be self-contained and recompute every number it states.
The operator commits this batch in three groups as soon as it is verified, outside the daily run windows: (1) the docs known limits; (2) the basket helper; (3) Amendment 4 with its scripts in ONE atomic commit. F13 is decided: on 2026-12-07 (about 23:40 UTC) the user chose route (b), logged in research/trading/v2/LOG.md (entry "2026-12-07, decision: F13 route (b)"). research/trading, config, src and tests are in model 2's clean-tree check (src/fearsignal/trading/protocol.py:145), so each group is committed whole.

Where you work: ONLY the scratch clone CLONE=${CLONE} (branch evalfix-m2, cloned from production at ${BASE}). The production repo /home/user/fear-signal is READ-ONLY: never write there; use git --no-optional-locks for any git read there. Leave your changes UNCOMMITTED in the clone (the operator commits). Python: \`${PY} ...\`; tests: \`${PY} -m pytest <files> -q -p no:cacheprovider\`. With PYTHONPATH set, fearsignal and its protocol paths resolve to the clone.

Data you may read (all pre-sample): CLONE/data/raw/ holds read-only byte copies of model 2's hash-locked inputs (config/trading_inputs.json: pit_signals.parquet, pit_market.parquet, pit_refits.json, trade_ohlcv.parquet, dev.parquet, holdout.parquet, live_frozen_20261127.parquet; each matches its hash and ends on or before 2026-11-27). Committed files: outputs/trading/dev/**, outputs/trading/holdout/**, outputs/trading/v2/**, outputs/trading/monitor_oc.json, placebo.json, sizing_*.json, config/trading_selected.json, research/trading/** and docs/** (read-only except your files). Every script you write must cut its pre-sample inputs at 2026-11-27 and refuse (exit non-zero) if a later row reaches it; post-read and live-run modes are built and tested on synthetic fixtures only.
Blind to live outcomes: never open, cat, grep, list the contents of, or load production's data/ directory, outputs/live/, outputs/trading/live/, outputs/trading/long/CW/paper/, any firings log or marker, or outputs/**/prospective* (in the clone or in production). Learn file formats from the code that writes them (src/fearsignal/trading/live.py, prospective.py). Tests use synthetic fixtures under tmp_path only.

NEVER RUN THE READ. Model 2's read is a single look. Never run any fearsignal CLI subcommand (no trading-prospective, trading-live, trading-dev, trading-holdout, trading-placebo, live, refresh, prospective: nothing). Never call any function that starts, records or attempts a read, or that writes a read result, marker, RUNLOG, the firings log or outputs/trading/live/. Pure functions (diagnostics.event_diagnostics, backtest and engine helpers, the monitors' rule functions, monitor_oc.py's simulation functions) may be imported and called on synthetic or pre-sample data. No MCP tools, no network, no git push, no commits.

Never change: src/fearsignal/; config/ except the new config/p21_companions_pins.json (track MA only); research/live/ (all of it); CW's files (research/trading/long/**, config/trading_long_cw*.json, tests/test_long_cw.py); research/trading/read_sensitivity.py, config/read_sensitivity_pins.json, research/trading/p22_companions.py, research/trading/monitor_oc.py and their outputs (outputs/trading/monitor_oc.json included); docs/LIVE.md, docs/LAYERS.md, docs/PREREGISTRATION_v3.md; outputs/ except the output files your task names; any existing line of research/trading/PROSPECTIVE.md (the docs tracks only ADD lines). Touch only the files your task names.

Statistics rules: nothing fit or selected on sessions after 2026-11-27; never compute a P2-1 or P2-2 read statistic (gate mean, s.e., t, per-event mean, QLIKE difference) on any sample session (2026-11-30 or later). Amendment 4 changes no claim, threshold, consequence, N = 400, tier rule or src: it adds reported-only lines and procedure. Monte Carlo work: fixed seeds, stated draw counts, Monte Carlo s.e.; deterministic JSON outputs (sorted keys, indent 1, trailing newline) so a rerun is byte-identical.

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
    p21_sha256: { type: 'string' },
    pins_match: { type: 'boolean' },
    sha_in_amendment_matches: { type: 'boolean' },
    cross_issues: { type: 'array', items: { type: 'object', properties: { file: { type: 'string' }, problem: { type: 'string' }, fixed: { type: 'boolean' } }, required: ['file', 'problem', 'fixed'] } },
    commit_plan: { type: 'array', items: { type: 'object', properties: { title: { type: 'string' }, files: { type: 'array', items: { type: 'string' } }, hunks: { type: 'string' }, body: { type: 'string' } }, required: ['title', 'files', 'hunks', 'body'] } },
    notes: { type: 'string' },
  },
  required: ['ok', 'diff_files', 'forbidden_touched', 'tests', 'reproducible', 'p21_sha256', 'pins_match', 'sha_in_amendment_matches', 'cross_issues', 'commit_plan', 'notes'],
}

const MA = `TASK MA (new reported-only post-read script for P2-1; audit F11 fix A, F12 fix (a)-(f) with conflict C4, F1 fix (3) for P2-1/ND1): research/trading/p21_companions.py.
Files you may create: research/trading/p21_companions.py, config/p21_companions_pins.json, tests/test_p21_companions.py, outputs/trading/p21_rehearsal_2026.json. Nothing else. Track MB writes research/trading/monitor_oc_2026.py, which simulates the rates of this script's labels: keep each label a pure, importable function of an event table (MB imports it, or duplicates it with a test asserting equality).
Read first: audit F11, F12 and F1 (fix (3)) in full, conflicts C4 and C6; research/trading/PROSPECTIVE.md in full (P2-1: the gate series, its SB(20) s.e., the per-event line with CR1 by 5-session episode; Consequences; monitors; Amendments 1-3: how a reported-only post-read script refuses before the read, finds the read's marker-verified result and byte-copied inputs, reproduces the read within 1e-12, and is pinned); research/trading/p22_companions.py, research/trading/read_sensitivity.py and config/read_sensitivity_pins.json (the models to follow); src/fearsignal/trading/prospective.py (how the read builds ND1's trades and the gate series; where it writes its result, marker and byte copies), src/fearsignal/trading/diagnostics.py (event_diagnostics) and the code that calls it in survivors() (find it), all read-only; the audit's scratch folders named in the context.
Requirements:
1. Post-read mode. It refuses unless a completed, marker-verified read exists (the exact files, from prospective.py). It works only on the read's own rebuilt ND1 trades from the read's byte-copied inputs, as p22_companions.py does, and first reproduces the read's per-event n and mean and the P2-1 gate mean, s.e. and t within 1e-12, refusing on a mismatch. It writes its own output file outside the read's files (choose the path as p22_companions.py does, and say it). Lines:
   - F11 line 1: the gate series' basket-neutral calendar-time alpha, with the same SB(20) s.e. as the claim; beside it, the gate with b0 = 0.2092 times the basket leg removed (find 0.2092 in committed dev outputs and cite it; if it is not there, compute it from dev data and say so).
   - F11 line 2: N1 exactly as on dev, plus 20-session entry-block clusters with t(G-1), and b x mean(R_B) in percentage points.
   - F11 line 3: the user's real alternatives, the rotation (R_B - R_i) and to-cash (-R_i - cost), with block-cluster s.e.
   - F11 write-up flags: line 1 fails one-sided 0.05 -> "claimed by the declared rule; not separable from the AI basket's drift"; N1's point estimate <= 0 -> "N1 fails as declared on dev".
   - F12 (a)-(f) exactly as the fix lists them: event_diagnostics on the ND1 trial called exactly as survivors() calls it (n_placebo 200, seed 2), giving the 1/H mean and its SB(20) t, the leave-one-episode-out minimum t, the drops from removing the top 5 and top 10 events, the intercept, the plain basket, by-year lines and the 1/H placebo percentile; the per-event one-sided p from CR1 by episode against t(G-1), with G and the largest episode's share; the per-event mean with a calendar-time s.e.; the gate mean's placebo percentile; the share of the gate mean from sessions with at most 2 open positions; the gate t and the per-event mean without each episode, each name and each segment.
   - Labels. "rests on one episode or name" exactly as F12 defines it. For the 1/H line apply conflict C4's resolution: report the 1/H line as a number with its interval, and either drop the "not robust to the weighting" label or print it only beside its two conditional rates (choose one and say why). Each printed label carries its rates P(label | no effect) and P(label | dev effect), read by key from outputs/trading/monitor_oc_2026.json (track MB writes it; refuse if a key is missing).
   - ND1's episode influence (F1 fix (3)): name P2-1's episode rule exactly (the per-event CR1's 5-session episode rule as the read defines it; find it in src) as an importable function; the leave-one-episode-out lines above are its influence lines.
   Nothing it computes can change a claim, tier or consequence. Its docstring says so, says it never starts or attempts the read and never writes the read's files, and says that its SHA-256 is pinned in config/p21_companions_pins.json (a later edit is a dated, disclosed amendment).
2. Pins. config/p21_companions_pins.json pins p21_companions.py (and any other file outside src that it executes) the way config/read_sensitivity_pins.json pins read_sensitivity.py, without touching read_sensitivity.py, its pins or p22_companions.py (F11: so read_sensitivity.py and v3's A1 path stay byte-identical). The script refuses when a pinned file differs, with Amendment 2's repin-reason rule.
3. Rehearsal mode (F11: rehearse on 2026-01-02..11-27 only). Run every line on ND1's events of 2026-01-02..2026-11-27, rebuilt from the hash-locked inputs in CLONE/data/raw exactly as the committed 2026 read built them (find that code and its committed outputs under outputs/trading/holdout/** or outputs/trading/v2/**; reproduce the committed 2026 per-event n and mean first and refuse on a mismatch). Write outputs/trading/p21_rehearsal_2026.json deterministically. It refuses any row after 2026-11-27 and never touches the read's files. The labels' rates may be absent in rehearsal if MB's file does not exist yet: then print "rates: pending monitor_oc_2026.json" and say so in open_issues.
4. Tests (synthetic only, under tmp_path): post mode refuses without a completed read and on a reproduction mismatch; the pins refusal; the labels and write-up flags on synthetic event tables (a one-episode claim gets the label; a broad one does not); determinism; rehearsal refuses a row after 2026-11-27.
Run rehearsal mode for real. Keep runtime in minutes. Return the rehearsal's key numbers with the audit's figures beside them where the audit has them (b 0.21 on dev and 0.28 in 2026; intercept 1.66% (t 1.44) on dev and 1.40% (t 0.70) in 2026; INOD 8.1% of the 2026 weight against 1.85%; effective 36 of 54 events), the post-mode output schema, and the test tail.`

const MB = `TASK MB (operating characteristics from dev-built worlds; audit F13 fix (i) and its disclosure, F12's label rates with conflict C4): research/trading/monitor_oc_2026.py.
Files you may create: research/trading/monitor_oc_2026.py, outputs/trading/monitor_oc_2026.json, tests/test_monitor_oc_2026.py. Nothing else.
Read first: audit F13 and F12 in full, conflicts C4 and C6; research/trading/PROSPECTIVE.md (monitors ~504-600: the sequential guard, demotions, the OC table at ~578-586 and the sentence at ~586); research/trading/monitor_oc.py and outputs/trading/monitor_oc.json (the dev OC, from one bootstrap of 28 dev episodes); src/fearsignal/trading/prospective.py and live.py (the monitors' exact rules: the guard's look schedule, the demotion checks, tier_after and tier_after_review), read-only; the audit's scratch folders (f13-skeptic, f13-fix-skeptic, f12-*, m2-dependence, m2-power).
1. Monitor OC. First reproduce outputs/trading/monitor_oc.json exactly (bytes, or every number) by calling monitor_oc.py's own functions with output redirected to a scratch path; never overwrite the committed file. Then, with the same simulation design, give the OC for 2026's ND1 episodes (events of 2026-01-02..2026-11-27 rebuilt from the hash-locked inputs as the committed 2026 read built them; the audit counts 16 episodes) beside dev's 28, labelled a sensitivity, at the dev effect, half of it and zero (and -1% and -2% per event if cheap): guard suspends, at least one demotion, two demotions, Tier 0 by the end. Report each rate's Monte Carlo s.e. (and the episode-resampling spread if you can), the seeds and draws, and the ratios the audit states, recomputed (a guard firing 4.7-6.5 times likelier with no edge than at the dev effect, about twice as likely as at half of it). The audit's figures, dev/2026: guard 6.1/10.8%, 18.5/26.9%, 39.6/51.1%; Tier 0 24/23%, 46/45%, 67/69%. Report every disagreement with the audit and its cause; never force agreement.
2. The review procedure (F13 (i)). A "review" mode reruns monitor_oc.py from the hash-locked inputs into a scratch path and passes only if the rerun matches outputs/trading/monitor_oc.json byte for byte and ND's dev mean in config/trading_selected.json (+2.32%). It reads no live outcome. Exit 0 on a pass; on a fail, non-zero with the reason. Conflict C6 notes that this review cannot fail on its own terms: say so plainly in the docstring and in key_numbers.
3. Label rates (F12 with C4). In dev-built worlds of N = 400 sessions (resample dev's ND1 episodes, keeping the day-level dependence and the gate's calendar-time weighting), at zero effect and at the dev effect, give the rates of (a) "rests on one episode or name" (F12: without its most influential episode or name, the one-sided p >= 0.05 or the per-event mean <= 0) and (b) the 1/H line's "one-sided p >= 0.05" event (the audit says about 40% of claims get it whatever the true effect). For each: P(label | no effect) and P(label | dev effect), overall and among claimed samples, with Monte Carlo s.e. and their ratio. Track MA writes the label functions in research/trading/p21_companions.py: import them if they exist when you finish; otherwise implement the same definitions and add a test asserting equality on a fixed synthetic table (the recheck aligns them).
4. Inputs cut at 2026-11-27 (refuse a later row); deterministic JSON; runtime in minutes, not hours; tests on synthetic fixtures (refusal, determinism, a tiny-draw run, the review mode's pass and fail on synthetic files).
Run it for real to write outputs/trading/monitor_oc_2026.json. Return the tables with the audit's figures beside them.`

const MC = `TASK MC (reported-only helper for the close message's ND triggers; audit F11 fix C; docs/DAILY_MESSAGE.md, Open items, item 3): research/reports/nd_firing_basket.py.
Files you may create: research/reports/nd_firing_basket.py, tests/test_nd_firing_basket.py. Nothing else (the amendment track edits docs/DAILY_MESSAGE.md afterwards).
Read first: docs/DAILY_MESSAGE.md (The model-2 line; Triggers: the ND guard and ND demotion rows and their short forms; Open items, item 3); audit F11 (fix C) and F13; research/trading/PROSPECTIVE.md's monitors (~504-600); src/fearsignal/trading/live.py and prospective.py, read-only: which events a guard look uses, which 40 windows a demotion check uses, the trading-live record's fields (status.ND.monitor.new_firings with rule, at_event and event; the tickets and their windows), how the AI basket return R_B and the hedge leg are computed for ND1 tickets, and which bar files the live path reads; research/reports/earnings_ahead.py and research/reports/layers_budget.py (the style of a print-only report helper: a --text form, a JSON form, refusals).
Requirements:
1. Given a trading-live record (a path argument) and the bars the live path uses (learn the paths from the code; never open production's live files), when the record shows a new ND guard or demotion firing, compute the mean AI basket return over the windows that firing used (guard: the windows of the events the guard look used; demotion: the last 40 windows), with the window count and the date span, exactly as model 2 defines R_B for ND1 (same basket, same return convention as the tickets). With no new firing, print "no ND firing" and exit 0. For a window with a missing or non-final bar, refuse (exit 3, "refused: ...") and name the windows; never print a partial mean.
2. Output: a JSON form and a one-line --text form for the trigger's short form, for example "basket return over the firing's 25 windows (YYYY-MM-DD to YYYY-MM-DD): mean +1.2%". Reported only: it never changes a tier, writes nothing under outputs/ or data/, and imports src/fearsignal read-only.
3. Tests (synthetic records and bars under tmp_path only): guard and demotion window selection on a synthetic monitor history; the mean on a hand-computed example; refusal on a missing bar; "no ND firing".
Never run it on production files. Return the window rules with their source lines, the output forms, and the test tail.`

const MD = `TASK MD (docs known limits; audit F22, F21's residual line, F11 fix B, F12's known limit): docs only, no code.
Files you may change: README.md (lines 61-63 only); docs/TRADING.md (only at the places F22 names, the known limits at ~152-162, ~203-210, ~308-315, ~355-357 and ~462-469, plus its tiers section for F11 B); research/trading/v2/LOG.md (one dated entry appended at the bottom); research/trading/v2/H_VOL.md (one dated note near lines 9-10, added lines only); research/trading/PROSPECTIVE.md (ONLY added lines: one dated known-limit note at the end of the "## Consequences" section, for F11 B and F12; no existing line changes). Nothing else. A later track appends Amendment 4 to the end of PROSPECTIVE.md and another LOG.md entry: leave the end of PROSPECTIVE.md to it.
Read first: audit F22, F21 (and its residual line), F11 and F12 in full; the audit's scratch notes (F22-skeptic-handled, skeptic-F22, f22-fix-skeptic, f21-*); README.md, docs/TRADING.md, research/trading/v2/LOG.md (:156, :169, :220), research/trading/v2/H_VOL.md and PROSPECTIVE.md (Amendment 1's P2-2 limits) in full.
Apply F22 fix (1)-(6) exactly: the README wording; the heading text; each computation named separately; never attach an EWC figure to the -0.060; "about 7 and 6 s.e." marked SB(20); Amendment 1's limits beside P2-2; the known limits at :152-162; the dated LOG.md entry qualifying :156, :169 and :220; the dated H_VOL.md note. Add F21's residual line at TRADING.md:308-315 (a non-claim keeps the tier and is inconclusive, while a sign-branch Tier 0 is evidence against the dev effect). Add F11 B's known limit (TRADING.md's tiers section and the PROSPECTIVE.md note): a P2-1 claim measures a hedged share payoff and says nothing about puts; the declared put paper log and the dev check were never built; about a third of the 2024-26 per-event excess was basket drift. Add F12's known limit: no rule yet tells the user when a claim rests on one episode or one name; Amendment 4 will add reported-only lines. F22 (7): the diagnostic is deferred; compute nothing.
Check every number you write against a committed file (cite path:line or output key: outputs/trading/v2/**, outputs/trading/sizing_qlike_2026.json, H_VOL's outputs, PROSPECTIVE.md's Amendment 1), or label it "audit estimate (2026-12-05)". Do not rewrite pre-registered text: qualify it in dated entries.
Return a diff summary per file with every number and its source.`

function ME(rs) {
  return `TASK ME (docs; runs after MA, MB, MC and MD): model 2's Amendment 4, its logged reason, and the daily-message notes.
Files you may change: research/trading/PROSPECTIVE.md (ADDED LINES ONLY: "### Amendment 4 (2026-12-08): ..." appended after Amendment 3 at the end, in Amendments 1-3's style; and one added line right after the paragraph at ~586 that ends "it is a risk control's cost, not a claim's: ...", pointing to Amendment 4's correction; no existing line may change); research/trading/v2/LOG.md (one dated entry appended after MD's entry: Amendment 4's logged reason); docs/DAILY_MESSAGE.md (only: Open items item 3 and the "not computed" clauses in the ND guard and ND demotion rows and their short forms, now that research/reports/nd_firing_basket.py exists, worded to its actual output forms; and, as a SEPARATE hunk that goes with Amendment 4's commit, the ND rows' 2026 operating characteristics cited to outputs/trading/monitor_oc_2026.json keys in place of "audit estimate" where computed values exist, using the computed values); docs/TRADING.md (only: a pointer to Amendment 4 beside MD's tiers-section note, if useful).
What the other tracks built (read their files in the clone; these are their final reports):
${rs.map(r => JSON.stringify(r).slice(0, 5000)).join('\n')}
Amendment 4 content (read audit F11, F12, F13 and F1 fix (3), conflicts C4 and C6, synth.do_not_change; apply them exactly):
- Header in Amendments 1-3's form: the date; reported-only and procedure only; no claim, threshold, consequence, N = 400, tier rule or src change. When: written on 2026-12-07/08, before any sample ND1 window could close (the first possible exit is 2026-12-30 09:30 New York: signal 11-30, entry 12-01, H 20) and before any of its lines was computed on a sample session. List the sample sessions that had traded by the commit. For a commit before 2026-12-08 09:30 New York they are 2026-11-30, 12-01, 12-02, 12-03, 12-04 and 12-07 (6 sessions; check them with the calendar code, read-only); the operator updates the list at commit time if the commit is later. Disclose plainly: the trading-live output the operator runs at each close prints each open ticket's return and excess marked to that close (check src/fearsignal/trading/live.py's printing and say exactly what it prints); the daily messages showed the action sheet; no P2-1 or P2-2 statistic (gate mean, s.e., t, per-event mean) was computed on any sample session; the eval audit (research/evals/audit_2026-12-05/result.json) and every agent that built this amendment were blind to live outcomes.
- F11 A: the three lines and the write-up flags as p21_companions.py implements them, with the script path, the pins file, the output path, the refusal and reproduction rules, and the rehearsal's values (outputs/trading/p21_rehearsal_2026.json keys) as reference values only.
- F12: lines (a)-(f); the "rests on one episode or name" label with its rates from dev-built worlds (monitor_oc_2026.json keys); C4's resolution for the 1/H line; after the read, the routine reports ND's tier with any label that applies.
- F13: (i) the review is mechanical (monitor_oc_2026.py's review mode; its pass condition; it reads no live outcome; it is proposed within 5 sessions after the read and logged), with C6's plain note that it cannot fail on its own terms. (ii) It cannot lift a suspension or undo a demotion before the read; audits of vendor revisions or the pipeline are not grounds to reverse a firing. (iii) The route after a P2-1 claim with pending_review: the user chose (b) on 2026-12-07 (research/trading/v2/LOG.md, entry "2026-12-07, decision: F13 route (b)"): there is no route back to Tier 2, and Tier 2 would need a further declared test. Say it was the user's choice between the audit's two options, name option (a) in one line as the option not chosen, and say that C6's printing question therefore does not arise (the sheet prints the record's tier verbatim, as it does now). Then the OC sensitivity from monitor_oc_2026.json (dev's 28 episodes beside 2026's 16, at the dev effect, half of it and zero), the likelihood-ratio reading (a guard firing means "smaller than the dev estimate", not "gone"), and the corrected wording of the ~586 sentence: quote the original, give the corrected sentence; the pointer line after ~586 says "Corrected in Amendment 4." and nothing more.
- ND1's episode influence (F1 fix (3)): the episode rule and the leave-one-episode-out lines.
- F11 D and E: no live put logger is built; the Tier-2 consequence is not amended (it sits in src tree e448f96, which model 2 and CW both pin).
- The pinned script's SHA-256 (compute it with sha256sum in the clone; the recheck recomputes it); any later edit of p21_companions.py is a dated, disclosed amendment.
The LOG.md entry: dated and plain: why Amendment 4, what it adds, that it changes no claim, and that its scripts and outputs are committed with it in one atomic commit.
Return the Amendment 4 text, every number with its source, and the SHA you recorded.`
}

const LENSES = {
  MA: [
    `statistics: rerun the rehearsal yourself; check the reproduction rules (per-event n and mean; gate mean, s.e. and t, to 1e-12), the alpha regression and the b0 leg removal, CR1 by episode against t(G-1), the calendar-time s.e., the placebo percentiles, the leave-one-out lines, the labels against F12 and C4, and that event_diagnostics is called exactly as survivors() calls it; recompute two lines independently with your own code on the rehearsal window.`,
    `rules and safety: check it can never start or attempt the read and never writes the read's files, marker, RUNLOG or the firings log; that it refuses before a completed read and on a mismatch; that the pins work as read_sensitivity's do without touching read_sensitivity.py, its pins or p22_companions.py; that rehearsal refuses inputs after 2026-11-27; that nothing outside the allowed files changed (git -C ${CLONE} status --porcelain; git -C ${CLONE} diff ${BASE}); that every disagreement with the audit is explained, not hidden.` ],
  MB: [
    `statistics: rerun the script; check monitor_oc.json is reproduced exactly; check the 2026 episode set and how it is built; check the simulated monitors apply the exact rules in prospective.py and live.py; check the label-rate worlds keep the dependence and the calendar-time weighting; recompute one OC cell and one label rate independently with your own code.`,
    `rules and scope: inputs cut at 2026-11-27 with a tested refusal; determinism; the review mode reads no live file and its pass condition is exactly F13 (i); C6 stated plainly; the committed monitor_oc.json untouched (git -C ${CLONE} diff ${BASE} -- outputs/trading/monitor_oc.json is empty); allowed files only; every audit disagreement explained.` ],
  MC: [
    `correctness and blindness (one combined lens): run the tests; check the window rules against prospective.py and live.py line by line (the events a guard look uses; the demotion's last 40 windows); check the basket definition and return convention against the ND1 tickets'; check the refusal on missing bars and the "no ND firing" path; check it writes nothing and that neither the builder nor the tests opened production's live files (fixtures only); check only allowed files changed.` ],
  MD: [
    `accuracy: check every number and citation against committed files and the audit; check F22 (1)-(6) applied exactly (no EWC figure attached to the -0.060; SB(20) marks; the heading text; Amendment 1's limits beside P2-2); F21's residual line; F11 B; F12's limit.`,
    `integrity and scope: confirm no pre-registered text was rewritten (git -C ${CLONE} diff ${BASE} shows only the allowed edits: README lines 61-63, docs/TRADING.md at the named places, an appended research/trading/v2/LOG.md entry, added H_VOL.md lines, added PROSPECTIVE.md lines inside Consequences only); the docs are plain and unambiguous; README.md still renders.` ],
  ME: [
    `accuracy: check every number and citation in Amendment 4 and the notes against p21_rehearsal_2026.json, monitor_oc_2026.json, committed files and the audit; the session list against the calendar code; each disclosure against the code it describes (what trading-live prints); the route text and C6; the DAILY_MESSAGE.md edits against nd_firing_basket.py's actual output forms; the recorded SHA-256 against sha256sum research/trading/p21_companions.py.`,
    `pre-registration integrity: confirm no existing line of research/trading/PROSPECTIVE.md changed (git -C ${CLONE} diff ${BASE} -- research/trading/PROSPECTIVE.md shows only added lines: MD's Consequences note, the pointer after ~586, Amendment 4 at the end); Amendment 4 changes no claim, threshold, consequence, N, tier rule or src; it never invites an interim look or a second read; its reported-only lines cannot change a tier; the LOG.md reason is dated and plain; DAILY_MESSAGE.md changed only where the task allows.` ],
}

function verifyPrompt(key, built, lens) {
  return `${CONTEXT}
You are an adversarial verifier for track ${key}. Your lens: ${lens}
The builder's report: ${JSON.stringify(built).slice(0, 9000)}
Inspect the clone's current files and the diff (git -C ${CLONE} diff ${BASE}; new files via git -C ${CLONE} status --porcelain). Do not edit any file (you may write scratch scripts under ${SCR}/m2verify-${key}/ only). Report only real defects, each with concrete evidence (a command and its output, or file:line); default to reporting when a requirement is unmet. Severity: blocker = a wrong number or behaviour, a broken rule or lock, anything that touches the read, a live file or a prospective file; major = a missed requirement or a misleading statement; minor = wording or style.`
}

function fixPrompt(key, built, defects) {
  return `${CONTEXT}
You are the fixer for track ${key}. Builder's report: ${JSON.stringify(built).slice(0, 6000)}
Verifier defects (all of them): ${JSON.stringify(defects).slice(0, 24000)}
For each defect, check it against the files yourself. If it is real, fix it within the track's allowed files and rerun what it affects (rerun scripts that write outputs so the outputs match the code; rerun the tests). If it is not real, reject it with a concrete reason. Keep every output deterministic. Return what you applied, what you rejected and why, the tests you ran with their tails, the files changed, and the final key numbers.`
}

async function track(key, prompt, phaseName) {
  const built = await agent(`${CONTEXT}\n${prompt}`, { label: `build:${key}`, phase: phaseName, schema: BUILD })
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
  () => track('MA', MA, 'Build'),
  () => track('MB', MB, 'Build'),
  () => track('MC', MC, 'Build'),
  () => track('MD', MD, 'Build'),
])
const done = first.filter(Boolean)
const missing = ['MA', 'MB', 'MC', 'MD'].filter(k => !done.find(r => r && r.key === k && r.built))
if (missing.length) log(`tracks without a build result: ${missing.join(', ')}`)

phase('Amendment')
const summaries = done.map(r => ({ track: r.key, built: r.built && { files: r.built.files_changed, summary: r.built.summary.slice(0, 2500), key_numbers: r.built.key_numbers.slice(0, 2500), open_issues: (r.built.open_issues || []).map(x => x.slice(0, 300)) }, fix: r.fix && { applied: r.fix.applied.map(a => a.slice(0, 300)), final_numbers: (r.fix.final_numbers || '').slice(0, 2500) } }))
const me = await track('ME', ME(summaries), 'Amendment')

phase('Recheck')
const recheck = await agent(`${CONTEXT}
You are the final rechecker of the whole M2 batch in the clone. Tracks and their results: ${JSON.stringify([...summaries, { track: 'ME', built: me.built && { files: me.built.files_changed, summary: me.built.summary.slice(0, 4000) }, fix: me.fix && { applied: me.fix.applied.map(a => a.slice(0, 300)) } }]).slice(0, 32000)}
Do all of this, fixing small cross-track inconsistencies yourself within the batch's files (say what you changed):
1. Scope: list every changed or new file (git -C ${CLONE} status --porcelain; git -C ${CLONE} diff --stat ${BASE}). Allowed: research/trading/p21_companions.py, config/p21_companions_pins.json, tests/test_p21_companions.py, outputs/trading/p21_rehearsal_2026.json, research/trading/monitor_oc_2026.py, outputs/trading/monitor_oc_2026.json, tests/test_monitor_oc_2026.py, research/reports/nd_firing_basket.py, tests/test_nd_firing_basket.py, README.md (lines 61-63), docs/TRADING.md, research/trading/v2/LOG.md (appended entries only), research/trading/v2/H_VOL.md (added lines only), research/trading/PROSPECTIVE.md (added lines only), docs/DAILY_MESSAGE.md (the named edits only). Anything else is a forbidden touch: revert it and report it. Confirm git -C ${CLONE} diff ${BASE} -- src is empty and git -C ${CLONE} rev-parse HEAD:src/fearsignal is e448f96512dda7d6558e7baed4d9671914c0a3ca with no working-tree change under src; CW's locked files, read_sensitivity.py, its pins, p22_companions.py, monitor_oc.py and outputs/trading/monitor_oc.json are untouched; nothing exists under outputs/trading/prospective* or outputs/trading/live in the diff. Delete bytecode caches you or others created (never under data/).
2. Consistency: p21_companions.py's label functions equal what monitor_oc_2026.py simulates (import, or a tested equality); every Amendment 4 number equals its source key; the DAILY_MESSAGE.md edits match nd_firing_basket.py's output forms and monitor_oc_2026.json.
3. Reproducibility: rerun monitor_oc_2026.py, its review mode, and p21_companions.py's rehearsal into a scratch copy under ${SCR}/m2recheck/ and compare bytes with the outputs in the clone; report each result. If a full rerun takes over 30 minutes, use the scripts' reduced-draw test mode and say so.
4. Tests: run all new test files, every existing test file that imports a changed module, and tests/test_action_sheet.py, tests/test_reports.py and the existing model-2 test files (tests/test_trading*.py or as named); give pass counts and tails.
5. Pins and SHA: the SHA-256 values in config/p21_companions_pins.json equal sha256sum of the pinned files; Amendment 4's recorded SHA-256 equals sha256sum research/trading/p21_companions.py. If either differs, update only the recorded value and report it.
6. Commit plan, in this order: (1) the docs known limits: README.md, docs/TRADING.md, research/trading/v2/H_VOL.md, MD's LOG.md entry and MD's PROSPECTIVE.md note; (2) research/reports/nd_firing_basket.py, its tests, and the DAILY_MESSAGE.md basket-helper hunks; (3) Amendment 4's atomic commit: PROSPECTIVE.md's pointer and Amendment 4, the LOG.md reason, p21_companions.py with its pins, tests and rehearsal output, monitor_oc_2026.py with its output and tests, the DAILY_MESSAGE.md hunk that cites monitor_oc_2026.json, and the TRADING.md pointer to Amendment 4 if any. Where two commits touch one file, say exactly which lines or hunks each takes, so the operator can stage them. Plain bodies, no attribution lines.
Return ok=true only if no forbidden file is touched, the tests pass, the outputs reproduce and the SHAs match.`, { label: 'recheck', phase: 'Recheck', schema: RECHECK })

return { tracks: done, me, recheck }