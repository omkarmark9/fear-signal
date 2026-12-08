export const meta = {
  name: 'batch-s-build',
  description: 'Build batch S items from a final plan in a blind clone: build, two verify lenses, fix, docs integration with per-group snapshots, recheck loop',
  phases: [
    { title: 'Build', detail: 'one builder per item, code + tests, docs staged' },
    { title: 'Verify', detail: 'two independent lenses per item' },
    { title: 'Fix', detail: 'apply confirmed defects per item' },
    { title: 'Docs', detail: 'integrate staged docs in commit-group order, snapshot after each group' },
    { title: 'Recheck', detail: 'fresh full recheck, fix, repeat (max 3 rechecks)' },
  ],
}

const A = args
const ITEMS = A.items

const BUILD = {
  type: 'object',
  properties: {
    item: { type: 'string' },
    files_changed: { type: 'array', items: { type: 'string' } },
    staged_docs: { type: 'array', items: { type: 'object', properties: {
      target: { type: 'string' }, stage_file: { type: 'string' }, note: { type: 'string' } }, required: ['target', 'stage_file'] } },
    tests: { type: 'object', properties: {
      command: { type: 'string' }, passed: { type: 'integer' }, failed: { type: 'integer' }, skipped: { type: 'integer' },
      deselected: { type: 'array', items: { type: 'string' } } }, required: ['command', 'passed', 'failed'] },
    outputs_produced: { type: 'array', items: { type: 'string' } },
    spec_deviations: { type: 'array', items: { type: 'string' } },
    open_choices_adopted: { type: 'array', items: { type: 'string' } },
    blindness_log: { type: 'string' },
    locked_files_unchanged: { type: 'boolean' },
    notes: { type: 'string' },
  },
  required: ['item', 'files_changed', 'staged_docs', 'tests', 'spec_deviations', 'blindness_log', 'locked_files_unchanged'],
}

const DEFECT = { type: 'object', properties: {
  id: { type: 'string' }, item: { type: 'string' },
  severity: { type: 'string', enum: ['blocker', 'major', 'minor', 'nit'] },
  file: { type: 'string' }, line: { type: 'integer' },
  claim: { type: 'string' }, evidence: { type: 'string' }, fix: { type: 'string' }, reproduced: { type: 'boolean' } },
  required: ['id', 'severity', 'file', 'claim', 'evidence', 'fix'] }

const VERIFY = {
  type: 'object',
  properties: {
    item: { type: 'string' }, lens: { type: 'string' },
    defects: { type: 'array', items: DEFECT },
    checks_run: { type: 'array', items: { type: 'string' } },
    verdict: { type: 'string' },
  },
  required: ['item', 'lens', 'defects', 'checks_run', 'verdict'],
}

const FIX = {
  type: 'object',
  properties: {
    item: { type: 'string' },
    applied: { type: 'array', items: { type: 'string' } },
    rejected: { type: 'array', items: { type: 'string' } },
    files_changed: { type: 'array', items: { type: 'string' } },
    tests: { type: 'object', properties: { command: { type: 'string' }, passed: { type: 'integer' }, failed: { type: 'integer' } }, required: ['command', 'passed', 'failed'] },
    staged_docs_updated: { type: 'array', items: { type: 'string' } },
    notes: { type: 'string' },
  },
  required: ['item', 'applied', 'rejected', 'files_changed', 'tests'],
}

const DOCS = {
  type: 'object',
  properties: {
    snapshots: { type: 'array', items: { type: 'object', properties: {
      group: { type: 'string' }, dir: { type: 'string' }, files: { type: 'array', items: { type: 'string' } },
      sha256_pins: { type: 'array', items: { type: 'string' } } }, required: ['group', 'dir', 'files'] } },
    files_changed: { type: 'array', items: { type: 'string' } },
    outputs_regenerated: { type: 'array', items: { type: 'string' } },
    checks: { type: 'array', items: { type: 'string' } },
    issues: { type: 'array', items: { type: 'string' } },
  },
  required: ['snapshots', 'files_changed', 'checks', 'issues'],
}

const RECHECK = {
  type: 'object',
  properties: {
    defects: { type: 'array', items: DEFECT },
    tests: { type: 'array', items: { type: 'object', properties: {
      command: { type: 'string' }, passed: { type: 'integer' }, failed: { type: 'integer' }, skipped: { type: 'integer' }, seconds: { type: 'number' } },
      required: ['command', 'passed', 'failed'] } },
    checks_run: { type: 'array', items: { type: 'string' } },
    clean: { type: 'boolean' },
    summary: { type: 'string' },
  },
  required: ['defects', 'tests', 'checks_run', 'clean', 'summary'],
}

const BLIND_TESTS = 'tests/test_live_extras.py::test_extra_scores_are_written_once_per_outcome_and_carried_over and tests/test_live_review3.py::test_extra_scores_skip_a_forecast_across_a_retracted_closure'

const COMMON = `You are working on batch S of the eval-audit fixes for the fear-signal project (plan: ${A.plan_key}).

Clone (your only writable repository): ${A.clone} (branch ${A.branch}). Production at /home/user/fear-signal is READ-ONLY to you: never write there, never run git commands that change it, never run its daily routine, and never run the v3 read or any fearsignal prospective command anywhere.
Staging directory for drafts, notes and probes: ${A.stage}.
The final plan is ${A.plan_file} (JSON). Each item's entry is under items[] with its id. Read your item's entry in full (spec, inputs, outputs, tests, docs_changes, lock_interactions, blindness, open_questions) and the plan's notes, data_needs, commit_groups and changes_from_draft. The plan governs. Where it and a committed declaration it cites disagree, the committed declaration governs: follow it and record the difference.
Open questions: adopt each recommendation exactly as the plan writes it; the orchestrator has accepted them all. Every adopted choice must appear in the item's staged docs.

Hard rules:
1. No network, no MCP tools. No git commit, push, merge, rebase, reset, stash, checkout, switch or restore in any repository. Read-only git (status, diff, path-limited log, show of non-blind paths, ls-files, grep) is fine.
2. Blindness. These paths are deleted from the clone's working tree and must stay unseen: outputs/live/, outputs/trading/live/, outputs/trading/long/CW/paper/, outputs/trading/long/CW/prospective/, any marks.jsonl or exits.jsonl, data/raw/archive/, data/raw/prospective.parquet, data/raw/live*.parquet, data/raw/trade_ohlcv_live.parquet. Never open, list, cat, grep, git show, check out or restore them, in the clone or in production, and never run code that reads them. Exclude them from every git grep (pathspecs ':!outputs/live' ':!outputs/trading/live' ':!outputs/trading/long/CW/paper'). Never use git log with --stat, -p or --name-only unless it is path-limited to non-blind paths. 'git status' lists their deletions by name only; that is expected, so look no further.
3. Always deselect these two tests, which read a blind git blob: ${BLIND_TESTS}.
4. Locked files stay byte-identical: config/frozen_v3.json; src/fearsignal/**; research/live/{layers,earnings_pit,guard,livecal,fit_layers}.py; config/layer_*.json; config/layers_lock.json; research/trading/long/CW.md; config/trading_long_cw*.json; research/trading/long/cw*.py; tests/test_long_cw.py; outputs/trading/long/CW/dev/events_CW1.csv. Before you return, confirm 'git diff --stat' over those paths is empty.
5. Never fit or select anything on sessions after 2026-11-27.
6. Shared files are staged, not edited, by builders and per-item fixers: ${A.shared_files}. Only the docs stage (and a recheck fixer) edits them.
7. Run Python from the clone root with the system python3 (python3 -m pytest -q -p no:cacheprovider ...). Keep runs scoped. Never add files outside your item's paths and the staging directory.
8. House style for docs: plain English, short sentences, every claim cited file:line, matching the target file's existing style and wrap width.

${A.context}`

function buildPrompt(it) {
  return `${COMMON}

YOUR TASK: BUILD item ${it.id} (${it.title}).
1. Read the plan entry for ${it.id} in full, then every file and line it cites before you write code: the modules you will call, the declarations it implements, the tests you will extend.
2. Implement exactly the plan's spec: the script, its CLI and refusals, its outputs' schema, and every test listed under 'tests', numbered as the plan numbers them. Touch only the item's own paths (shared files are staged).
${A.build_extra}
3. Run your new tests, and the existing test files that import the modules you call or change, until they pass. Report the exact command and counts.
4. Stage the docs under ${A.stage}/${it.id}/ as the context above describes. Also write ${A.stage}/${it.id}/NOTES.md: what a verifier should check first, every ambiguity you resolved and how, and anything you could not do.
5. Return the structured report. In blindness_log, list every command that touched git history or files outside your item's paths, and confirm none opened a blind path.`
}

function verifyPrompt(it, lens, b) {
  const rep = JSON.stringify(b || {}).slice(0, 7000)
  return `${COMMON}

YOUR TASK: VERIFY item ${it.id} (${it.title}) through the "${lens.name}" lens. A builder has finished; its report is below. Another verifier covers a different lens independently.
Focus: ${lens.focus}
Method: read the plan entry, then the code, tests and staged docs (${A.stage}/${it.id}/). Run the item's tests yourself. Put any probe scripts under ${A.stage}/${it.id}/verify_${lens.key}/ and never edit a tracked file in the clone.
Report only defects you have confirmed by reading the code and, where you can, reproducing them. Give evidence for each (file:line, the command and its output). Severity: blocker (wrong result, rule breach, a blind read), major (a deviation from the spec or declaration that matters, a missing refusal or test), minor (a doc inaccuracy, a weak test), nit (style). An empty defect list is a valid answer.

Builder's report (truncated):
${rep}`
}

function fixPrompt(it, defects) {
  return `${COMMON}

YOUR TASK: FIX item ${it.id} (${it.title}). Two verifiers reported the defects below. For each: confirm it by reading the code (reproduce where you can). If it is real, fix it in the item's own files or its staged docs under ${A.stage}/${it.id}/. If it is not real, reject it with a one-line reason. Then rerun the item's tests and the existing test files that import the modules it calls or changes. Append to ${A.stage}/${it.id}/NOTES.md what you changed and why.

Defects:
${JSON.stringify(defects).slice(0, 24000)}`
}

function itemSummary(r) {
  if (!r) return null
  const b = r.b || {}
  return {
    item: b.item,
    files: b.files_changed,
    staged: (b.staged_docs || []).map(s => s.stage_file),
    deviations: b.spec_deviations,
    choices: b.open_choices_adopted,
    verify: (r.vs || []).map(v => ({ lens: v.lens, verdict: v.verdict, defects: (v.defects || []).map(d => `${d.id} [${d.severity}] ${d.claim}`.slice(0, 300)) })),
    fix: r.fix ? { applied: r.fix.applied, rejected: r.fix.rejected, files: r.fix.files_changed, tests: r.fix.tests } : null,
  }
}

phase('Build')
const perItem = await pipeline(ITEMS,
  it => agent(buildPrompt(it), { label: `build:${it.id}`, phase: 'Build', schema: BUILD }),
  (b, it) => parallel(A.lenses.map(l => () =>
    agent(verifyPrompt(it, l, b), { label: `verify:${it.id}:${l.key}`, phase: 'Verify', schema: VERIFY })))
    .then(vs => ({ b, vs: vs.filter(Boolean) })),
  async (r, it) => {
    const defects = r.vs.flatMap(v => (v.defects || []).map(d => ({ ...d, lens: v.lens })))
    if (!defects.length) { log(`${it.id}: no defects from either lens`); return { ...r, fix: null } }
    const fix = await agent(fixPrompt(it, defects), { label: `fix:${it.id}`, phase: 'Fix', schema: FIX })
    return { ...r, fix }
  })

const summaries = perItem.map(itemSummary)
const missing = ITEMS.filter((it, i) => !perItem[i]).map(it => it.id)
if (missing.length) log(`Items with no result (dropped by a failed stage): ${missing.join(', ')}`)

phase('Docs')
const docs = await agent(`${COMMON}

YOUR TASK: DOCS INTEGRATION. Builders and fixers have finished every item; their summaries are below. ${A.docs_task}

Item summaries:
${JSON.stringify(summaries).slice(0, 30000)}`, { label: 'docs', phase: 'Docs', schema: DOCS })

phase('Recheck')
const rounds = []
let clean = false
for (let round = 1; round <= 3; round++) {
  const prior = rounds.map(x => ({ round: x.round, defects: (x.recheck && x.recheck.defects || []).map(d => `${d.id} [${d.severity}] ${d.claim}`.slice(0, 300)), fix: x.fix ? { applied: x.fix.applied, rejected: x.fix.rejected } : null }))
  const rc = await agent(`${COMMON}

YOUR TASK: RECHECK round ${round}. Recheck the whole batch with fresh eyes: items ${ITEMS.map(i => i.id).join(', ')}. Builders, verifiers, fixers and the docs stage have finished. ${A.recheck_task}
Report only confirmed defects with evidence, each with its item. Set clean=true only if there is no blocker, major or minor defect.

Item summaries:
${JSON.stringify(summaries).slice(0, 20000)}

Docs stage report:
${JSON.stringify(docs || {}).slice(0, 6000)}

Earlier recheck rounds:
${JSON.stringify(prior).slice(0, 8000)}`, { label: `recheck:${round}`, phase: 'Recheck', schema: RECHECK })
  const entry = { round, recheck: rc, fix: null }
  rounds.push(entry)
  if (!rc) { log(`recheck ${round} returned nothing`); break }
  const serious = (rc.defects || []).filter(d => d.severity !== 'nit')
  if (rc.clean && !serious.length) { clean = true; break }
  if (round === 3) { log('recheck still reports defects after round 3; stopping for the orchestrator'); break }
  entry.fix = await agent(`${COMMON}

YOUR TASK: FIX the recheck's defects (round ${round}). For each defect below: confirm it by reading the code (reproduce where you can). If it is real, fix it; you may edit any file of this batch, including the shared files. If you change a pinned script or a reference output, also redo what depends on it: ${A.repin_task}. If a defect is not real, reject it with a one-line reason. Rerun the affected tests.

Defects:
${JSON.stringify(serious).slice(0, 24000)}`, { label: `recheck-fix:${round}`, phase: 'Recheck', schema: FIX })
}

return { perItem, docs, rounds, clean }
