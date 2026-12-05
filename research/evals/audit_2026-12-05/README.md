# Eval audit, 2026-12-05

The user asked that the evals be right for the kind of problem this is:
rare tail events that cluster in episodes, and few trades. This audit
checked every eval against that: model 1 and its layers, model 2 and CW.
Its agents were blind to live outcomes.

`result.json` is the audit's record, unedited:
- 5 maps of the evals;
- 75 raw findings, merged into 24 distinct ones (F1–F24): 18 confirmed and
  6 rejected, none unverified, and 2 dropped;
- the gaps;
- the synthesis: the verdict, what is right, what not to change, the
  conflicts it resolved (C1–C7) and the plan.

**Verdict.** The core design fits:
- one locked read per model at a fixed N;
- inference that allows for dependence (stationary bootstrap, or EWC t);
- clustering by episode or cohort;
- low power stated in advance;
- course correction only through new versions.

The weak points were in presentation and interpretation.

**Where the fixes went.**
- Batch U, merged 2026-12-05 (0d1f6d9):
  - the action sheet;
  - the alarm's fields;
  - the caveat numbers, the earnings line and the decided-loss count;
  - `docs/DAILY_MESSAGE.md`;
  - the known limits in `docs/LIVE.md`, `docs/LAYERS.md` and
    `research/trading/long/LOG.md`.
- Batches A3 (due 2026-12-23), M2 (due 2026-12-29/30) and S (companion
  scripts by their deadlines): see the 2026-12-05 checkpoint in
  `research/trading/v2/LOG.md`.

This is a frozen record: later batches cite it and do not edit it.
