# Analysis scripts of the ANT study

These are the exact scripts that produced the numbers in `REPORT.md`, `FAILURES.md` and the forecast log, copied
unchanged from the study's working directory. They read downloaded data (prices, option chains, event tables)
that is not committed, and each one hardcodes that working directory's path. To rerun them, point that prefix at
your own copy, for example:

```
sed -i 's#/tmp/claude-0/[^"]*/scratchpad/ant#/path/to/your/ant#' research/single/analysis/*.py
```

The expected layout under that directory is `data/` and `panel/` (downloaded prices and chains), `facts/`
(event tables with sources), `analysis/` (these files) and `results/` (outputs). Run them with `python -I`; they
import the reusable modules from `research/single` through `common.py`.

| Script | Produces |
|---|---|
| `tier1_ipo.py`, `tier1_index.py`, `tier1_moves.py`, `tier1_ar.py`, `holm.py` | The 11 pre-registered tests, companions and the Holm table |
| `tier2_moves.py` | The 360-cell grid for 10%+ moves (StepM, deflated Sharpe, overfitting probability) |
| `backtests.py`, `bt_episodes.py` | The strategy table (trades, episodes, regimes, years) |
| `solution_test.py`, `regime_test.py`, `market_split.py`, `trend_split.py` | The drop-rebound rule and the final calm/volatile test |
| `p10_*.py`, `spx_tradable_check.py`, `index_profile.py`, `letf_check.py`, `vol_decay.py` | Diagnostics behind the report's caveats |
| `ant_pmodel.py`, `ant_overlays.py`, `vol_forecast.py`, `pmodel_oos.py` | The real-world price model and its out-of-sample test |
| `ant_q.py`, `ant_qweights.py`, `ant_exits.py`, `ant_vehicles.py` | Option-implied odds, exits and vehicles for ANT |
| `make_forecasts.py`, `append_conditional_fix.py`, `corrections_1215.py`, `append_runup_1215.py`, `append_firsttrigger_1215.py` | The rows of `outputs/single/forecasts.csv` |
| `graph_export.py` | The data behind the path map page |
| `make_calendar.py` | `CALENDAR.md`, from the event table and the player cards |
