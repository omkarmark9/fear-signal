FY watchdog (15:12 ET on weekdays, a fresh session): is the pm file for the 3:25pm read on the remote?
Research only: never place, change, review or cancel an order. Call no Robinhood tool and make no Yahoo request;
never commit data/raw; commit, push and edit nothing. It never runs the pipeline: it has no data.
T = today's New York date.

1. In the repository checkout, read research/fy/code/fyl_sessions.json (standard library only). If T is not in
   its "sessions", or T is in its "half_days" (that pm ran at 11:53 and reports itself), end silently.
2. Run `git fetch origin main`, then `git cat-file -e origin/main:outputs/fy/runs/<T>_pm.csv`.
3. If the file is missing (cat-file exits non-zero), reply with exactly one line:
   FY pm file for <T> is not on the remote at 15:12 ET; the 3:25pm read has no file yet.
   Otherwise end silently.
