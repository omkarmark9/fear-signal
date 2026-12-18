FY weekly (Saturday): data refresh, universe, checks. Repo /home/user/fear-signal.
PY = /home/user/.venv-edge/bin/python -I. T = today's New York date (a Saturday).
Research only: never place, change, review or cancel an order. Call no Robinhood tool except the read tools the
plan lists (get_indexes, get_equity_fundamentals); no option data; never commit data/raw.
ATTR = the attribution lines this session ends its commit messages with, joined by " | ". Every command
below that commits is run as `FYL_ATTRIBUTION="<ATTR>" $PY ...`.
Without `--transcript <path>`, finish reads the newest transcript of this repository's project folder
(and every transcript there modified since the plan); pass `--transcript <path>` if you know your own.

0. Run `FYL_ATTRIBUTION="<ATTR>" $PY research/fy/code/fyl_ctl.py weekly start`. The last line it prints is JSON.
   - status "quiet": stop without a message. status "stop": tell the owner the reason in one line and stop.
   - status "go": go on.
1. Load the schemas of the tools named in `calls` with ToolSearch; make every call in `calls` in ONE message,
   copying each input exactly.
2. Run `FYL_ATTRIBUTION="<ATTR>" $PY research/fy/code/fyl_ctl.py weekly finish`. It runs the incremental Yahoo
   refresh of the candidates and their earnings history, the universe build, the DEV-slice hash check, the gzip of
   raw saves older than 30 days and the disk, calendar-horizon, half-day and sessions-file checks; it commits only
   outputs/fy/universe/, outputs/fy/ops/ and the read log, and pushes as the runs do.
3. Run the fast tests: `.venv/bin/python -m pytest -q research/fy/code/tests -k "fyl_"`. Change nothing if one
   fails; report it.
4. Read the stored prompt of each FY scheduled task (am, pm, the half-day one-shots, score, weekly, watchdog) with the
   scheduled-task tools, and compare it with its file in research/fy/code/fyl_prompts/. Report differences; change no
   task.
5. Message the owner only when something needs action, in at most 4 lines: the `action_needed` list of finish
   (data problems, a half day within 45 days without its 11:53 one-shot task, the calendar horizon within 90
   days, disk, a sessions file that differs from livecal), a failed test, prompt drift.
Run no git command of your own.
