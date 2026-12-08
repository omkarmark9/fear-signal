# Daily messages

Added 2026-12-05, for the eval audit of that day: findings F2+F7, F3, F6,
F9, F10, F11, F13, F14, F15, F16, F19 and F24, completeness gap 2, and
conflicts C1, C3 and C7. This file is the contract for the two messages the
scheduled tasks send (their times: docs/LAYERS.md:559-571):
- the **pre-open message**, sent by the 06:12 run, its retry or the 08:38
  backstop;
- the **close message**, sent by the 16:47 close evaluation.

Each message has at most 8 lines. The routines run every scoring and
monitoring step as before; this file changes only what the messages quote.
It was decided on in-sample and 2026-holdout evidence only; no prospective
outcome was used to design it.

How numbers are cited here:
- a key such as `at_risk.top5` is a key of `outputs/reports/caveats.json`,
  which `research/reports/caveat_numbers.py` writes from v3's in-sample
  files (849 origin days, 2023-07-07..2026-11-20, each scored on the next
  session; key `window`);
- a number marked "audit estimate (2026-12-05)" is the audit's own figure;
  no committed code computes it;
- every other number is quoted from the line cited.

## Rules for every message

1. **Sources.** A message is built only from committed records and the
   printed output of committed scripts:
   - the forecast, layers and score files that `research/live/guard.py`,
     `layers.py` and `extra_scores.py` write;
   - `research/live/alarm.py`, read only after its SHA-256 check
     (docs/LIVE.md:546-551);
   - `research/live/action_sheet.py`, `research/reports/earnings_ahead.py
     --target T --text` and `research/reports/layers_budget.py` (its JSON,
     which holds its one-line summary as `line`);
   - the trading-live record, and CW's paper files: the latest session
     file (`outputs/trading/long/CW/paper/session_*.json`), the tickets'
     `sample` tag and the fills' `status` (The CW line);
   - the fixed caveats below.
2. **Never quoted.**
   - A per-session Brier comparison (docs/LIVE.md:348-357).
   - F2's harm-stop t, or any running t.
   - Reaction-row counts, hits or hit rates before F2's read, and F2's
     drift rate, rows or window (conflict C1; docs/LAYERS.md:435-443).
   - Model 2's running per-event statistics (the monitor's `running`
     field), a ticket's marks, or any working/not-working label.
   - CW's marks or returns (research/trading/long/LOG.md:3524-3525).
   - The RPS, Brier or log ratio of an extra score, and the pooled line
     of EXTRA_SCORES.md (docs/LIVE.md:329-337).
   - A running mean, running t or win count of V1's vol scores (audit F16,
     item C).
3. **The never-aggregate rule.** Its master copy is docs/LIVE.md:313-346.
   What its exemption covers is at :329-337, and what it does not reach
   at :338-344. The messages quote only what declared code computes
   (alarm.py's output, the layers' states, model 2's monitors as the sheet
   prints them, CW's session file) and the counts the rule does not reach
   (sessions and files, as layers_budget.py counts them; CW's counts and
   states; one session's own score line; the list of a fired alarm's
   flagged sessions). No message adds a count of its own, splits the
   alarm's flags by direction, or compares a count with a null rate.
4. **Direction.** Each flag is reported with its direction, read from the
   session's score file (docs/LIVE.md:412-418):
   - "count above range" or "count below range": `realized_count_ge_3sigma`
     against `count_range_90`. Below can happen only when the range's lower
     end is above 0;
   - "M_pct above range (fear rose faster than its analogs)" or "M_pct
     below range (fear faded faster)": `realized_m_pct` against
     `m_pct_range_90`;
   - "inside" when neither holds.
5. **Provisional.** A figure from Yahoo's bars of the same day is marked
   "provisional": Yahoo's newest bar is provisional (docs/LIVE.md:238-240).
6. **Caveats** come only from "Fixed caveats" below, each in its message
   text and only when its condition holds. No other caveat, verdict or
   advice is added. The messages relay what the declared rules print; they
   never place, route or approve an order.
7. **Uncommitted helpers.** If git shows uncommitted changes in
   research/reports, the routine still runs earnings_ahead.py and
   layers_budget.py, but the message quotes neither. Each of their slots
   says "not quoted (uncommitted changes in research/reports)".
   (Uncommitted changes in research/live stop the run before any message.)

## The tally

One phrase gives the alarm's state (docs/LIVE.md:260-281 and :521-551):

> Alarm: S scored, F flagged; most in any 20: m; latest 20: t (alarm at 9;
> it cannot see over-forecasts)

- S, F, m and t are alarm.py's `sessions_scored`, `flagged`,
  `max_in_any_20` and `trailing_20`. trailing_20 is reported only; no rule
  reads it (docs/LIVE.md:525-528).
- No split by direction. No committed code computes one; the audit's
  optional direction counter (its plan, step 12) would, with its null
  bands committed first. Each flag's direction is on its own scores line,
  and a firing lists its window's flagged sessions with theirs (Triggers).
- Once `alarm` is true, add: "fired at {first_fired.session} (window
  {window_start}..{window_end}, {flags_in_window} flags)". The firing
  itself is stated once, as a trigger.
- When the SHA-256 check fails, the whole phrase is: "Alarm not read:
  alarm.py does not match the SHA-256 in docs/LIVE.md:546". No other part
  of the message repeats it.
- After 400 scored sessions this alarm ends (docs/LIVE.md:532-536), but
  alarm.py has no cap (docs/LIVE.md:537-540). So once `sessions_scored`
  passes 400, the phrase is "Alarm ended at 400 scored sessions
  (docs/LIVE.md:532-540)", and alarm.py's output starts no trigger. If the
  run that passes 400 shows `alarm` true for the first time, the process
  items say: "alarm.py fired in the run that passed 400 scored sessions;
  whether its window lies within the first 400 needs a capped count (Open
  items)".

## The scores line

One line for each session whose first score was written since the last
message:

> Scored D (source[, provisional]): r drops vs Σq s (90% range lo-hi; none
> on pz of similar days); M_pct m vs lo-hi; direction; one session ≈ one
> observation of the day's common shock.

- From the session's first score file (`score_D_guarded.json`):
  `realized_count_ge_3sigma` (r), `model_mean` (s), `count_range_90`,
  `realized_m_pct` (m), `m_pct_range_90` and `source`. From its forecast:
  `count_ge_3sigma.realized_on_similar_days.p_zero` (pz).
- The direction follows rule 4.
- An unscoreable session is written "D unscoreable: no flag either way";
  a void one "D void (declared closure)". A late forecast adds "late
  forecast, counted".
- A revision of an earlier score goes to the process items, with its
  reason.
- On a day with a new flag, caveat C follows.
- With no new score: "Scores: none new", with the targets still waiting.

## The monitors line

One line, in this order (audit F2+F7, items F-H; F24, item 4). The tally
and the budget are always there; every other part only when it has
something to say.
1. **The tally** (above).
2. **F2's state.** In the pre-open it is on the Earnings line only (as
   earnings_ahead.py prints it), not here. In the close message, and in
   the pre-open on a day that is not a session, it comes from the latest
   layers file's F2 block, in earnings_ahead.py's words: "F2 displayed",
   "F2 harm-stopped", "F2 not displayed", "F2 not displayed (its monitors
   failed)" or "F2 not computed (reason)", then "drift label off" or
   "drift label on (outside validated range)". Only `computed`, `why`,
   `displayed`, `harm_stop.triggered`, `monitor_error` and `label` are
   read. Caveat L follows "drift label off".
3. **Tail and vol scores** written since the last message, as counts of
   files (`outputs/live/layer_scores/tail_*.json`, `vol_h*_*.json`), with
   caveat V when a vol score is counted.
4. **The budget** (audit F24, item 4), from layers_budget.py's JSON:
   "Sessions counted: F2 c of h, V1 h5 c of h, V1 h20 c of h" (each
   sample's `counted` and `happened`), then its `line`, verbatim. On a
   failed count: "decided losses: unknown (the count failed: ...)", the
   text its `--text` form prints.
5. **The newest extra-score outcome.** Of the extra-score files written
   since the last message (`outputs/live/extra_scores/<target>_<outcome>.json`),
   the newest of each kind, after "Extra, newest:", as its outcome against
   its forecast: "band
   stressed happened (given 0.21)" (`realized`, `p_realized_band`); "calm
   within 5: no (given 0.12)" (`realized`, `p`); "5-session vol 41% vs 80%
   range 25-38%: above" (`realized_annualized`, `range_80`). Never `rps`,
   `brier` or `log_realized_over_point` (audit F2+F7, item G; F19, item 2).
6. **Process items** that are not zero (audit F2+F7, item H): scores
   pending or overdue; void or unscoreable scores; late files; masked
   stock-days (`guards.gap_mask.masked`); names without a forecast
   (`guards.gap_mask.no_forecast_for`); snapshots not used
   (`earnings_snapshots_not_used`); a layers file written without an
   eligible earnings snapshot; files that do not count (layers_budget.py's
   reasons); score revisions; a model-2 record still STALE after the
   close's rerun; CW's refusals, late slots (`late_slots`) and crash
   repairs (crash_repairs.jsonl).

## The model-2 line

From `research/live/action_sheet.py` (audit F3, item 8; F11, item C),
headed "Model 2 (D):", where D is the record's next session:
- each next-session entry as the sheet prints it: family, ticker, tier,
  action, window and, for ND, the long put. Entries with the same family,
  tier, action and long put may share one clause, the action printed
  once: "ND (Tier 1): do not add before the window ends (a sell started
  mid-window was not tested): HHH (window to 2027-03-17), III (to
  2027-03-19); long put: not allowed below Tier 2". With no entry: "none
  in the record";
- ND's tier as "ND Tier n", and, only when they apply, "changed from Tier
  m since the last message", "suspended true", "demotions k" (k above 0),
  the sheet's pending_review line and its revision-difference line;
- the sheet's Bottom line, verbatim. At Tier 2 or above it carries "ND
  long puts: not evaluated; not recommended";
- after a typed exit, the sheet's caveat line, verbatim. At Tier 1 it
  reads: "Tier 1 pilot: dev edge marginal, 2026 read uninformative; one
  event's 20-session excess has sd about 11-14 points against an expected
  edge of 0-2." It may take its own line (drop order, step 2).
- **STALE.** When the sheet prints STALE, the line starts "Model 2:
  STALE (record for D, whose session has opened): no ND ticket is
  actionable at this open". The entries follow as the sheet prints them
  (each ND ticket only as "do not add ... until ..."). It ends "Bottom
  line: no current model-2 action: the record is stale.", with the puts
  clause when the sheet prints one. The sheet's "rerun the close steps" is
  an operator step, which close step 4 does; the message does not hand it
  to the user. The STALE line is never left out.
- When the sheet refuses: "Model 2: no sheet (action_sheet.py refused:
  reason)".

## The CW line

Counts and states only (research/trading/long/LOG.md:3524-3525, 2026-12-05
entry, item E):

> CW (paper research test, Tier t, not advice; not adopted on dev; harm
> look at session 242, read after L): CW1 c1, CW2 c2; next open D: CW1 b
> buys, s sells[, r rolls]; CW2 b buys, s sells[, r rolls]; at the D'
> close: fills f[ (n not entered)], exits e; open: CW1 x, CW2 y; new
> divergences d; stopped: no

- The label is the one the audit's plan asks for ("CW with counts only and
  its label"). t is the session file's `tier`, and L its
  `sample.last_session` (2028-11-08 if the lock was in time, CW.md:301).
- c1 and c2 are each variant's cohort tag: the `sample` field of that
  variant's latest buy or roll row in tickets.jsonl (rows without
  `corrects`), as written: "practice", "countable k/21" (CW1), "countable
  k/18" (CW2) or "after the sample" (research/trading/long/cw_paper.py:829-836).
  Before a variant's first ticket: "no tickets yet". A sell row carries the
  tag of the position it closes, so it is not used here.
- From the session file (cw_paper.py:2767-2773): `date` (D'), `next_open`
  (D), `next_open_actions` (counted by `variant` and `action`: buy, sell
  or roll; "next open D: no tickets" when it is empty), `counts.fills`,
  `counts.exits`, `counts.open_after_close` (per variant),
  `counts.divergences` (new ones only) and `stopped`.
- n counts the original rows of fills.jsonl (rows without `corrects`)
  whose `date` is D' and whose `status` is "not entered" (no open, or not
  tradable). It is left out when 0. No share counts, and nothing from
  marks.jsonl or exits.jsonl.
- `stopped` set: the CW trigger's text (Triggers).
- No session file for the last close: "CW: no session file for D; the
  latest is D'", then that file's line.
- The close skipped its CW step because research/trading/long had
  uncommitted files: "CW: not run tonight (uncommitted files in
  research/trading/long); the next run catches up and flags the session
  late", then the latest session file's line. It is said here only.
- A refusal: "CW: refused (its reason); operator step:
  research/trading/long/LOG.md".

## Pre-open template

T is the target session and O the session before it (the origin).

1. **Forecast.** "Fear O: M_pct m (band). T: P(acute or worse) p (in
   sample after a {band} close: b); bands ...; 3σ drops expected s (90%
   range lo-hi; none on pz of similar days)", then caveat K.
   - From forecast_T.json: `market.m_pct_today`,
     `market.p_next_acute_or_worse`, `market.next_band_probabilities`
     (highest first) and `count_ge_3sigma` (`model_mean`, and the q05-q95
     and `p_zero` of `realized_on_similar_days`). b is caveat B's value for
     O's band.
   - When O's M_pct is 1.5 or more, the analog basis follows the bands,
     then caveat P (audit F19, item 1). The basis is "N similar days" from
     `market.similar_days`, or, when `market.guard.fallback` is set, "the 40
     nearest days, the farthest d away" (`market.guard.farthest_distance`).
     Either way it adds "episodes not recorded" (Open items).
   - On a half-day (`target_is_half_day`), H's forecast follows the
     count: "H (half-day): Σq_half s (90% range lo-hi)", from layers_T.json's
     `H.sum_q_half` and the q05 and q95 of `H.count_range_half_day`, plus
     "outside H's validated domain" when `H.outside_validated_domain` is
     true.
   - The backstop adds which source it used, and why.
2. **At risk.** The 5 highest `stocks_q_next` with their q, then caveat R,
   and R-quiet, R-shock or R-half when they apply.
3. **Earnings.** earnings_ahead.py's line, verbatim (audit F14, items
   a-e). Then caveat L when it shows "drift label off", E1 when it shows
   "F2 displayed" and the next session is not a half-day, and E2 when it
   lists any name. When the helper refuses, its own line ("Earnings T:
   line unavailable (...); today's and tomorrow's reporters unknown.").
   Never "none".
4. **Scores.** The scores line, then caveat C on a flag day.
5. **Monitors.** The monitors line.
6. **Model 2.** Retired on 2026-12-08: no line (see "Retirement of model
   2 and CW (2026-12-08)" at the end of this file).
7. **CW.** Retired on 2026-12-08: no line (same section).
8. **Triggers.** One line for each trigger that fired since the last
   message; left out when none did (Triggers, below).
9. **Notes.** Left out when empty: the one-time statement. The note on
   uncommitted files in research/trading/long ended with CW's retirement
   (2026-12-08).

**On a day that is not a session** (`livecal.is_session`), lines 1-3 are
one line: "No session on T; the next session is D: its forecast and layers
come at D's pre-open." The monitors line then carries F2's state from the
latest layers file. Lines 4-9 are as above.

## Close template

1. **Today.** "T close (Yahoo, provisional): M_pct m (band); n stocks at
   x ≥ 3 (largest first: names[ and k more])", from the trading-live
   record's model-1 row for T (`M_pct`, `band`, `n_x_ge_3`, `x_ge_3`).
   `x_ge_3` holds at most 8 names (src/fearsignal/trading/live.py:157); k
   is n minus the names listed. Then when T's forecast scores, from
   forecast_T.json's `data.source`: a Robinhood-source forecast scores at
   the next pre-open; a Yahoo-source one scores tonight.
2. **Scores.** The scores line for each score written tonight, with
   caveat C on a flag day. Left out when there are none.
3. **Monitors.** The monitors line, with F2's state from the latest layers
   file.
4. **Model 2.** Retired on 2026-12-08: no line. Close step 4 still runs
   trading-live, only for line 1's model-1 row (Retirement, at the end).
5. **CW.** Retired on 2026-12-08: no line; the tracker no longer runs.
6. **Triggers.** One line for each trigger that fired tonight; left out
   when none did.
7. **Notes.** Left out when empty: the one-time statement, if the
   pre-open did not send it.

## What the close evaluation reads

The close evaluation (close step 6) reads only what the close message
needs:
- the trading-live record's model-1 row for T (`M_pct`, `band`,
  `n_x_ge_3`, `x_ge_3`), and forecast_T.json's `data.source`;
- the score files written tonight, for the scores line and each one's
  direction (rule 4), never `brier_model`, `brier_climatology` or
  `stocks_hit`; and each scored target's forecast, for
  `count_ge_3sigma.realized_on_similar_days.p_zero`;
- alarm.py's output, after the SHA-256 check. When `alarm` turns true:
  the first score files of the sessions in `first_fired`'s window, for
  their direction (Triggers);
- the latest layers file's F2 block: `computed`, `why`, `displayed`,
  `harm_stop.triggered`, `monitor_error` and `label` only, never
  `harm_stop.t` or the drift rate, rows or hits;
- the number of tail and vol score files written tonight;
- layers_budget.py's JSON: `line`, and each sample's `counted` and
  `happened`;
- the newest extra-score file of each kind, for the fields The monitors
  line names;
- (retired 2026-12-08) action_sheet.py and the trading-live record's
  model-2 fields are no longer read; only the record's model-1 row for T
  is (first item);
- (retired 2026-12-08) CW's files are no longer read: never marks, or the
  values in exits.jsonl;
- the process items.

It checks each trigger below. A firing is handled by the declared rule and
stated in the message: the rule, the direction where it has one, the
per-rule operating characteristics, and what follows.

## Triggers

| trigger | declared at | state | by chance | what follows |
|---|---|---|---|---|
| Model 1's alarm (`alarm` turns true while `sessions_scored` is at most 400) | docs/LIVE.md:260-269 | `first_fired` and its window, and the window's flagged sessions, each as "D count above", "D M_pct above" and so on (rule 4's words without their glosses). Each session's direction comes from its first score file: `score_D_guarded.json` where it exists, never a `_r<k>` revision, else `score_D.json`. Sessions in `void_after_declaration` and unscoreable ones are not listed. The number listed must equal `flags_in_window`; if it does not, the message says "the window's flags could not be matched to their score files" and lists none | with correct ranges, 0.007 / 0.026 / 0.078 over the 400-session run at a 10 / 12 / 14% null rate (docs/LIVE.md:279-281). It cannot see an over-stated q. With a correct q its firing chance swings with the analog pool, so a firing most likely marks an episode the pool lacks (docs/LIVE.md:431-448) | a dev-only investigation under docs/V3.md (declared candidates, selection on 2023-2025 walk-forward, the SPA gate), proposed to the user before it runs. v3 itself does not change (docs/LIVE.md:298-300) |
| F2's harm stop (F2 "harm-stopped") | docs/LAYERS.md:208-213 | the origin of the first layers file that shows it; never the t | about 0.11-0.13 across its looks when F2 has no effect (audit estimate (2026-12-05); docs/LAYERS.md:444-451, context only) | F2 is not displayed for the rest of its sample. q_F2 is still computed, written and scored, so the read is not impaired |
| F2's drift label (on) | docs/LAYERS.md:214-222 | on or off only | none quoted. The label is weak by design: it pools the sample's rows with pre-sample rows and is one-sided at 0.20, so a live rate of 0.25 never switches it on (docs/LAYERS.md:427-430) | F2 is labelled "outside validated range". Nothing is refitted inside the sample |
| ND's sequential guard (suspended) | research/trading/PROSPECTIVE.md:562-565 | the event k (`status.ND.monitor.new_firings`, rule guard) and the tier after it (Tier 0) | on dev episodes it suspends in 6% of runs at the dev effect, 18% at half of it and 40% at zero (PROSPECTIVE.md:578-582). On 2026's episodes, 10.8%, 26.9% and 51.1% (audit estimate (2026-12-05)). So about 1 run in 9-16 at the dev effect, 1 in 4-5 at half of it, and 2 in 5 to 1 in 2 with no edge. A firing is 4.7-6.5 times likelier with no edge than at the dev effect, but only about twice as likely as at half of it: it means "smaller than the dev estimate", not "gone" (audit estimate (2026-12-05)) | it stands until the read: the declared review on dev data only (PROSPECTIVE.md:565) has no defined procedure yet (audit F13). The mean basket return over the windows of the firing's events: "not computed" until the script in Open items, item 3, is committed |
| ND's demotion | PROSPECTIVE.md:566-570 | the event k (rule demotion) and the tier after it | at least one demotion in 22% of runs at the dev effect, 42% at half of it and 63% at zero (PROSPECTIVE.md:578-582): about 1 in 5, 2 in 5 and 2 in 3 | it stands until the read. A second demotion means Tier 0, pending a review on dev data only (PROSPECTIVE.md:570). The mean basket return over the last 40 windows: "not computed" until the script in Open items, item 3, is committed |
| CW's interim harm stop (`stopped`: "interim harm stop at D") | research/trading/long/CW.md:354-359 | the date | about 4-7% with no edge (audit estimate (2026-12-05); research/trading/long/LOG.md:3387-3396 and :3428). CW.md:359's 2.3% is normal theory | "Closed as harmful; Tier 0. The tracker stops issuing tickets. There is no read." (CW.md:365) |
| CW's read closes the tracker (`stopped`: "read FILE: OUTCOME") | CW.md:361-369 | the outcome | none quoted | the consequence at CW.md:363-369, written per LOG.md:3424-3427 |
| CW's section-7 monitors (only after a Tier-1 claim, 2029 or later) | CW.md:397-400 | the consequence and the number of cohorts behind it | P(fire) with no edge and with an edge, or their ratio, with a small-G interval; never a lone false-trigger probability (LOG.md:3492-3494; audit F15, item 4) | Tier 0; re-promotion only through a new prospective test (CW.md:398-400) |
| A broken panel that refetching does not fix | docs/LIVE.md:135-162 | what `guard.py check` reports broken, and the refetch tried | none quoted | no forecast from that source (the backstop may use the declared Yahoo fallback, docs/LAYERS.md:629-630). A layers file not written before the open loses F2's target and V1's h = 5 origin, which layers_budget.py counts |

**Short forms.** Each row has one short form, for drop-order step 5. A
short form keeps all four parts: the rule and its state (with the
direction where it has one), every operating characteristic of its row,
and what follows. They are:
- Alarm: "ALARM fired at D (window W1..W2, k flags: D1 count above; D2
  M_pct above; ...); by chance 0.007 / 0.026 / 0.078 over 400 sessions at
  a 10 / 12 / 14% null rate; it cannot see an over-stated q, and a firing
  most likely marks an episode the analog pool lacks; next: a dev-only
  investigation under docs/V3.md, proposed to you before it runs; v3 does
  not change."
- F2's harm stop: "F2 harm-stopped (layers file for D): not displayed for
  the rest of its sample, still computed and scored, so the read is not
  impaired; with no effect it fires about 11-13% of the time across its
  looks (audit estimate)."
- F2's drift label: "F2's drift label is on (layers file for D): F2 is
  labelled outside its validated range, and nothing is refitted; the label
  is weak by design (pooled with pre-sample rows, one-sided at 0.20)."
- ND's guard: "ND guard at event k: Tier 0; by chance about 1 run in 9-16
  at the dev effect, 1 in 4-5 at half of it, 2 in 5 to 1 in 2 with no
  edge, so it means smaller than the dev estimate, not gone; it stands
  until the read; basket return over the firing's windows: not computed."
- ND's demotion: "ND demotion at event k: Tier n to Tier n-1; by chance at
  least one demotion in about 1 run in 5 at the dev effect, 2 in 5 at half
  of it, 2 in 3 with no edge; it stands until the read (a second demotion
  means Tier 0 pending a review); basket return over the last 40 windows:
  not computed."
- CW's interim stop: "CW stopped by the declared rule at D (interim harm
  look); a stop happens about 4-7% of the time with no edge; closed as
  harmful, Tier 0, no more tickets, no read." (LOG.md:3428)
- CW's read: "CW read FILE: OUTCOME; its consequence, written per
  LOG.md:3424-3427."
- CW's section-7 monitors: "CW {guard or demotion} after k events (G
  cohorts): Tier 0; P(fire) with no edge a, with an edge b (or their
  ratio), small-G interval lo-hi; re-promotion only through a new
  prospective test."
- A broken panel: "{source} panel broken ({what guard.py check reports});
  refetch tried; no forecast from it{; the backstop used Yahoo}."

## Fixed caveats

Conflict C7's resolution replaces the fixed caveats with a pointer to a
committed caveat file. This section is that file. Every message ends its
last line with: "Caveats in full: docs/DAILY_MESSAGE.md#fixed-caveats".

How the pointer is applied (2026-12-05). The findings ask for a few words
beside the figures they qualify (F19 item 1, F6 item A, F10 item 3, F14
items c-d, F16 item C, F2+F7 item C), and a pointer alone would drop them.
So beside the pointer, a message keeps each caveat's message text below,
word for word and only when its condition holds. A message text holds only
those words and its key numbers; the full text and its sources stay here.
A message text is never shortened further. The drop order merges lines
instead, so a long day gives long lines, not missing caveats.

- **B, the band table** (every pre-open, beside P(acute or worse)).
  - Message text: "in sample after a {band} close: b", with calm 0.004 (3
    of 715 days), uneasy 0.038 (3 of 78), stressed 0.17 (6 of 36), acute
    fear or panic 0.40 (8 of 20 days) ("after an acute-or-worse close").
  - In full: the share of in-sample origin days whose next session was
    acute or worse, by the origin's band: calm 0.004 (3 of 715 days),
    uneasy 0.038 (3 of 78), stressed 0.167 (6 of 36), acute fear or panic
    0.40 (8 of 20 days, 7 episodes) (`market.band_transition.rows`; audit
    F19, item 1).
- **P, panic levels** (O's M_pct is 1.5 or more).
  - Message text: "P: at this level the analog figure did no better than
    the band table in leave-out replays; at origins ≥ 2 it averaged 0.61
    against 0.42 realized (19 days, 6 episodes); after any close ≥ 2.4 the
    fallback publishes 0.78-0.975, while in sample the next session stayed
    ≥ 2 after only 4 of 10 closes ≥ 2.3."
  - Sources: the 4 of 10 is `market.after_high_closes` (`closes_ge_2.3`);
    the other figures are audit estimates (2026-12-05), audit F19, item 1.
    See docs/LIVE.md:498-517.
- **K, the count** (every pre-open, after the expected count).
  - Message text: "K: the count ranks days no better than yesterday's
    count; its range barely beats a constant 0-14 and flags only too many
    drops."
  - Sources: docs/LIVE.md:38-45 (the range is one-sided and barely beats a
    constant 0-14). "Ranks days no better than yesterday's count" is an
    audit estimate (2026-12-05), audit F19, item 1.
- **R, the at-risk list** (every pre-open; audit F6, item A, with conflict
  C3).
  - Message text: "R: roughly a trailing-volatility screen (within-day AUC
    0.57); the top 5 were hit 1.8 times as often as all names but realized
    0.73 of their q in sample (2026: 0.8-0.9, not significant); fear days
    and q ≥ 0.10 show no consistent bias."
  - Sources: `at_risk.within_day_auc.mean_auc` (0.574),
    `at_risk.top5.realized_rate_over_all_pairs_rate` (1.78),
    `at_risk.top5.realized_over_stated` (0.73). The 2026 figure and the
    last clause are audit estimates (2026-12-05), audit F6, item A. See
    docs/LIVE.md:455-486.
  - **R-quiet** (a listed name has q ≥ 0.10 and the mean of T's
    `stocks_q_next` is below 0.0315,
    `at_risk.quiet_day_standouts.median_day_mean_q_next`). Message text:
    "standouts on quiet days realized about half their q in sample (0.50)"
    (`at_risk.quiet_day_standouts.realized_over_stated`).
  - **R-shock** (O had at least 5 names at x ≥ 3: O's first score file's
    `realized_count_ge_3sigma` once written, else the trading-live
    record's `n_x_ge_3` for O). Message text: "after a shock day like O (at
    least K names at x ≥ 3), the next session's drops ran R times Σq in
    sample (origin-defined)", with the tier that applies: at least 5,
    1.13; at least 10, 1.27; at least 20, 1.50 (`at_risk.after_shock_days`;
    conflict C3).
  - **R-half** (T is a half-day). Message text: "on half-days q is
    over-stated: all 7 in-sample half-days had at most one drop, against
    model means of 2.3-6.5" (docs/LIVE.md:366-367).
- **C, a flag day** (a new flag on the scores line).
  - Message text: "C: about 1 session in 7-8 is flagged by chance under
    correct ranges, more often after fear closes; one flag is not a
    verdict."
  - Sources: docs/LIVE.md:273-275 (0.12-0.14 out of sample); audit F2+F7,
    item C.
- **L, the drift label** (a line shows "drift label off"; audit F10, item
  3).
  - Message text: "L: the drift label pools pre-sample rows and is
    one-sided at 0.20, so a live rate of 0.25 never switches it on."
  - Source: docs/LAYERS.md:427-430. It shows no live number. Conflict C1
    removes the live drift rate, rows and window, not this fixed
    description (docs/LAYERS.md:435-443).
- **E1, p_E** (earnings_ahead.py prints "F2 displayed" and the next
  session is not a half-day; conflict C1).
  - Message text: "E1: F2 is display only and downside only: on a reaction
    session its q is p_E = 0.335, about 1 in 3 (fit 2023-11..2026-11;
    0.288 in 2026, 0.251 in 2026H2), against 3.38% for a stock-day in
    general."
  - Sources: docs/LAYERS.md:101 (0.3352), :112 (the fit window), :214-216
    (0.288, 0.251); docs/PREREGISTRATION_v3.md:23 (3.38%). No per-name q
    for the next session, no live hit rate and no trailing rate.
- **E2, carrying a report** (the Earnings line lists any name).
  - Message text: "E2: a position held at today's close carries the
    report; earnings risk runs both ways; not a sell or hedge signal."
  - Source: audit F14, item d.
- **V, vol scores** (a vol score is counted).
  - Message text: "(each vol score is one overlapping window)".
  - Sources: docs/LAYERS.md:373-374; audit F16, item C.

## The one-time statement

Sent once, in the Notes of the first message under this contract. It is
never deferred or left out; on a long day it moves with the Notes (drop
order, step 3) (audit F2+F7, item I):

> No skill verdict is possible before the declared reads, except through
> the declared triggers. The reads: F2 and V1 about 2028-01-05; v3 near
> 2028-06-28; model 2 after 2028-07-03; CW after 2028-11-08, with one
> interim harm look on 2027-11-23.

Where the dates come from:
- **F2 and V1.** `layers.py read` reads both layers together and waits for
  both samples (research/live/layers.py:708-713), each until the third
  session after its last bars (`READ_GRACE`, layers.py:687-699). F2's
  sample is 252 full sessions from 2026-12-02
  (config/layer_earnings_f2.json:36-37); V1's is 252 origins from
  2026-12-02 (config/layer_vol_v1.json:60-61). On the exchange calendar,
  with no closure declared, F2's last target is 2027-12-06 (the audit also
  dates it about 2027-12-06) and its last files can exist by 2027-12-09.
  V1's last h = 20 window ends 2027-12-31, so the read can run once
  2028-01-05 has closed. These dates were worked out on 2026-12-05 with
  `layers.f2_sample()`, `layers.v1_sample()`, `livecal.sessions_after()`
  and `READ_GRACE`; no committed output records them, and a declared
  closure moves them.
- **v3.** "expected to end near 2028-06-28" (docs/PREREGISTRATION_v3.md:22).
- **Model 2.** Its 400 sessions run 2026-11-30..2028-07-03
  (research/trading/PROSPECTIVE.md:26-28).
- **CW.** Sample sessions 2026-12-08..2028-11-08, if its lock was
  committed before 09:30 New York on 2026-12-07 (research/trading/long/
  CW.md:301); the interim harm look is at the 242nd session, 2027-11-23
  (CW.md:356).

## Drop order (conflict C7)

A normal pre-open has 7 lines and a normal close 4 or 5. When a message
would need more than 8, apply these merges in order, and stop as soon as
it fits. A merge joins whole lines. It never shortens a part or leaves one
out.
1. Put all scored sessions on one line. Each keeps its figures and
   direction; the tag "one session ≈ one observation of the day's common
   shock" closes the line once.
2. Put a typed exit's caveat on the model-2 line, right after its entry.
3. Put the Notes on the monitors line.
4. Pre-open: put the Earnings line on the at-risk line. Close: put the
   scores on the "today" line.
5. Put all triggers on one line, each in its short form (Triggers).

After all five, a pre-open has at most 7 lines (forecast; at risk with
earnings; scores; monitors with notes; model 2; CW; triggers), a pre-open
on a day that is not a session at most 6, and a close at most 5. Nothing
is ever left out: not a caveat whose condition holds, a fired trigger, a
STALE line, a typed exit with its caveat, the tally, the budget, the CW
line or the one-time statement. The caveat pointer always ends the last
line.

## Open items (2026-12-05)

Each is work outside this file. Until it is committed, the messages do as
stated above.
1. **A direction counter.** The audit's optional reported-only counter
   (its plan, step 12) would split the alarm's flags by direction, with
   its null bands committed before its first tally. Until then the tally
   carries no split.
2. **Analog episodes.** The forecast file records no episode count for its
   analog days (research/live/guard.py:379-401 and
   src/fearsignal/forecast.py:92-102 store `similar_days` and, for the
   fallback, `farthest_distance`), so the analog basis says "episodes not
   recorded" (audit F19, item 1). A reported-only helper outside every
   lock could apply the audit's episode rule (F20; `market.episode_rule`
   in caveats.json) to the analog days.
3. **ND firing basket return (audit F11, item C).** When ND's guard or a
   demotion fires, the message is to give the mean basket return over the
   windows that firing used. No committed code computes it, so the trigger
   says "not computed". A reported-only script outside every lock (for
   example `research/reports/nd_firing_basket.py`) is due before
   2026-12-30 09:30 New York: the first possible exit of a sample ND1
   window (signal 11-30, entry 12-01, H 20; audit F11's deadline). No ND
   event closes before then, so no guard look or demotion can fire
   earlier.
4. **A cap in alarm.py.** alarm.py counts the most flags over every
   window, with no cap at 400 scored sessions (docs/LIVE.md:537-540).
   Until a cap is committed, with alarm.py's new SHA-256 at
   docs/LIVE.md:546, the messages stop quoting the verdict past 400 (The
   tally).
5. **The pooled line of EXTRA_SCORES.md.** research/live/extra_scores.py:188-193
   still writes pooled means of the extra scores, computed but never read
   or quoted (docs/LIVE.md:329-337). Removing it is a change to that
   script.

## Worst-case examples

EXAMPLE, synthetic values, not a record. A pre-open on a panic morning,
from the backstop, with reports today and tomorrow, two new scores (one
flagged), the alarm firing, an ND typed exit and uncommitted files in
research/trading/long. Before any merge it needs 11 lines; drop-order
steps 1-3 bring it to 8.

```
Fear 2027-03-05: M_pct 2.62 (panic). 2027-03-08: P(acute or worse) 0.93 (in sample after an acute-or-worse close: 0.40, 8 of 20 days); bands panic 0.55, acute fear 0.38, stressed 0.05, uneasy 0.02, calm 0.00; analog basis: the 40 nearest days, the farthest 0.71 away; episodes not recorded. P: at this level the analog figure did no better than the band table in leave-out replays; at origins ≥ 2 it averaged 0.61 against 0.42 realized (19 days, 6 episodes); after any close ≥ 2.4 the fallback publishes 0.78-0.975, while in sample the next session stayed ≥ 2 after only 4 of 10 closes ≥ 2.3. 3σ drops expected 24.6 (90% range 3-71; none on 2% of similar days). K: the count ranks days no better than yesterday's count; its range barely beats a constant 0-14 and flags only too many drops. Source: Yahoo, the declared fallback (3 names still short on Robinhood at 08:38).
At risk 2027-03-08: AAA 0.31, BBB 0.22, CCC 0.19, DDD 0.18, EEE 0.17. R: roughly a trailing-volatility screen (within-day AUC 0.57); the top 5 were hit 1.8 times as often as all names but realized 0.73 of their q in sample (2026: 0.8-0.9, not significant); fear days and q ≥ 0.10 show no consistent bias. After a shock day like 2027-03-05 (at least 20 names at x ≥ 3), the next session's drops ran 1.50 times Σq in sample (origin-defined).
Earnings 2027-03-08: today: AAA (pm on 2027-03-05) (reported after the previous session's close or before 2027-03-08's open: the gap is not avoidable at the regular open; not a trade signal); tomorrow 2027-03-09: FFF (am tomorrow), GGG (date unverified) (report after 2027-03-08's close or before 2027-03-09's open, or may when the timing is unknown; not a trade signal); the next session (2027-03-09) is not a half-day; F2 displayed, drift label off. L: the drift label pools pre-sample rows and is one-sided at 0.20, so a live rate of 0.25 never switches it on. E1: F2 is display only and downside only: on a reaction session its q is p_E = 0.335, about 1 in 3 (fit 2023-11..2026-11; 0.288 in 2026, 0.251 in 2026H2), against 3.38% for a stock-day in general. E2: a position held at today's close carries the report; earnings risk runs both ways; not a sell or hedge signal.
Scored 2027-03-04 (Robinhood): 9 drops vs Σq 10.8 (90% range 1-27; none on 5% of similar days); M_pct 2.21 vs 1.70-2.66; inside. Scored 2027-03-05 (Robinhood): 31 drops vs Σq 12.0 (90% range 1-29; none on 4% of similar days); M_pct 2.62 vs 1.12-2.31; count above range and M_pct above range (fear rose faster than its analogs); one session ≈ one observation of the day's common shock. C: about 1 session in 7-8 is flagged by chance under correct ranges, more often after fear closes; one flag is not a verdict.
Alarm: 67 scored, 12 flagged; most in any 20: 9; latest 20: 9 (alarm at 9; it cannot see over-forecasts); fired at 2027-03-05 (window 2027-02-05..2027-03-05, 9 flags). 2 tail scores and 2 vol scores written (each vol score is one overlapping window). Sessions counted: F2 63 of 64, V1 h5 58 of 64, V1 h20 43 of 64; decided losses: F2 1 of 12 allowed, V1 h5 1 of 12 allowed, V1 h20 1 of 12 allowed (one more than the allowance impairs that read); by reason: F2: layers file late 1; V1 h5: layers file late 1; V1 h20: layers file late 1; pending within the 3-session grace: F2 0, V1 h5 0, V1 h20 0; overdue: none. Extra, newest: band panic happened (given 0.31); calm within 5: no (given 0.04); 5-session vol 62% vs 80% range 31-49%: above. Notes: uncommitted files in research/trading/long (tonight's CW step skips while they remain).
Model 2 (2027-03-08): ND DDD (Tier 1): typed exit, as a rotation: if held, sell at the open and put the proceeds into the rest of the AI basket until the window ends; do not buy the name before then. Window 2027-03-08 -> 2027-04-06. Long put: not allowed below Tier 2. Tier 1 pilot: dev edge marginal, 2026 read uninformative; one event's 20-session excess has sd about 11-14 points against an expected edge of 0-2. ND HHH (Tier 1): do not add before the window ends (a sell started mid-window was not tested). Window 2027-02-17 -> 2027-03-17. Long put: not allowed below Tier 2. ND Tier 1. Bottom line: the only declared action is ND's typed exit for new signals, as printed; no option trade (ND puts need Tier 2).
CW (paper research test, Tier 0, not advice; not adopted on dev; harm look at session 242, read after 2028-11-08): CW1 countable 4/21, CW2 countable 4/18; next open 2027-03-08: CW1 4 buys, 3 sells, 1 roll; CW2 3 buys, 3 sells; at the 2027-03-05 close: fills 0, exits 0; open: CW1 14, CW2 11; new divergences 0; stopped: no.
TRIGGER: ALARM fired at 2027-03-05 (window 2027-02-05..2027-03-05, 9 flags: 2027-02-08 count above; 2027-02-11 M_pct above; 2027-02-17 count above and M_pct above; 2027-02-18 M_pct above; 2027-02-23 count above; 2027-02-24 M_pct below; 2027-02-26 count above; 2027-03-02 M_pct above; 2027-03-05 count above and M_pct above). By chance 0.007 / 0.026 / 0.078 over 400 sessions at a 10 / 12 / 14% null rate; it cannot see an over-stated q, and a firing most likely marks an episode the analog pool lacks. Next: a dev-only investigation under docs/V3.md, proposed to you before it runs; v3 does not change. Caveats in full: docs/DAILY_MESSAGE.md#fixed-caveats.
```

EXAMPLE, synthetic values, not a record. A close on a panic day, with a
flagged Yahoo-source score, an ND demotion in tonight's record, the CW step
skipped for uncommitted files in research/trading/long, and an alarm.py
mismatch. It needs 6 lines, so no merge is needed.

```
2027-06-15 close (Yahoo, provisional): M_pct 2.95 (panic); 47 stocks at x ≥ 3 (largest first: AAA, BBB, CCC, DDD, EEE, FFF, GGG, HHH and 39 more). Today's forecast is Yahoo-source: it scores tonight.
Scored 2027-06-15 (Yahoo, provisional): 47 drops vs Σq 18.4 (90% range 2-44; none on 6% of similar days); M_pct 2.95 vs 1.40-2.61; count above range and M_pct above range (fear rose faster than its analogs); one session ≈ one observation of the day's common shock. C: about 1 session in 7-8 is flagged by chance under correct ranges, more often after fear closes; one flag is not a verdict.
Alarm not read: alarm.py does not match the SHA-256 in docs/LIVE.md:546. F2 displayed, drift label off. L: the drift label pools pre-sample rows and is one-sided at 0.20, so a live rate of 0.25 never switches it on. 1 tail score and 1 vol score written (each vol score is one overlapping window). Sessions counted: F2 131 of 134, V1 h5 126 of 134, V1 h20 112 of 134; decided losses: F2 2 of 12 allowed, V1 h5 2 of 12 allowed, V1 h20 2 of 12 allowed (one more than the allowance impairs that read); by reason: F2: layers file late 1, no layers file 1; V1 h5: layers file late 1, no layers file 1; V1 h20: layers file late 1, no layers file 1; pending within the 3-session grace: F2 1, V1 h5 1, V1 h20 0; overdue: none. Extra, newest: band panic happened (given 0.18).
Model 2 (2027-06-16): none in the record. ND Tier 0, changed from Tier 1 since the last message; demotions 1. Bottom line: no declared model-2 action.
CW: not run tonight (uncommitted files in research/trading/long); the next run catches up and flags the session late. CW (paper research test, Tier 0, not advice; not adopted on dev; harm look at session 242, read after 2028-11-08): CW1 countable 6/21, CW2 countable 6/18; next open 2027-06-15: no tickets; at the 2027-06-14 close: fills 0, exits 0; open: CW1 21, CW2 17; new divergences 0; stopped: no.
TRIGGER: ND demotion at event 40: Tier 1 to Tier 0. By chance at least one demotion happens in about 1 run in 5 at the dev effect, 2 in 5 at half of it, 2 in 3 with no edge. It stands until the read. The mean basket return over the last 40 windows: not computed (Open items, item 3). Caveats in full: docs/DAILY_MESSAGE.md#fixed-caveats.
```

## Retirement of model 2 and CW (2026-12-08)

On 2026-12-08 the owner retired model 2 (SR, ND, RF) and CW. Neither has
shown an edge, and ND's advice (do not buy a stock that just gapped down
on its own news; sell it if held) is common sense that needs ownership to
act on. Model 1 and its layers stay locked and unchanged. From the
pre-open of 2026-12-09:
- No message carries a model-2 line or a CW line: pre-open items 6 and 7
  and close items 4 and 5 are retired. A normal pre-open now has 5 lines,
  and a normal close 2 (3 with a scores line). The caveat pointer still
  ends the last line.
- The pre-open and the backstop no longer run action_sheet.py or read
  CW's files. The close no longer runs action_sheet.py or the CW tracker.
- The close still runs `fearsignal trading-live`, only because line 1
  ("Today") and caveat R-shock read its model-1 row (`M_pct`, `band`,
  `n_x_ge_3`, `x_ge_3`). Its model-2 entries are written but not read or
  quoted, and a STALE record is no longer a process item.
- The Triggers rows for ND's guard, ND's demotion, CW's interim harm
  stop, CW's read and CW's section-7 monitors no longer apply, and no
  message states them. The parts of the drop order and of "Nothing is
  ever left out" that name a STALE line, a typed exit or the CW line
  lapse with them.
- The reads end with them. Model 2's prospective read (after 2028-07-03)
  and CW's read (after 2028-11-08, with its interim look on 2027-11-23)
  will not run unless the owner revives them, which needs a new
  pre-registered test. CW's paper record ends at the 2026-12-08 close
  (fills 18; open CW1 9, CW2 9) and stays as written, unread.
- The sections above that define the model-2 line, the CW line and their
  trigger rows stay as the record of what was sent through 2026-12-08.
  Their line numbers do not move, because other files cite them.
