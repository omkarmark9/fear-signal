# CW dev run log (research/trading/long/CW.md 4.1)

- 2026-12-03 00:04:27 UTC: run started; reason: first run; HEAD fcf98559357f; lock 2d61d7679fa6 (commit fcf98559357f); rule code cw.py e81e1fc5da43; no return computed yet
- 2026-12-03 00:04:32 UTC: inputs dev.parquet 0f2b346ccd07, trade_ohlcv.parquet 6cae3d1d6851, pit_signals.parquet b02560aa7740, pit_market.parquet 18d389b8095c, pit_refits.json 65b2ba587c74 (match config/trading_inputs.json)
- 2026-12-03 00:04:32 UTC: signal counts reproduced (CW1 190 / 21 days, CW2 117 / 18, CW1 without the ND1 block 197, DW H63 201); computing returns now
- 2026-12-03 00:04:33 UTC: base runs done
- 2026-12-03 00:05:03 UTC: SPA done: calibrated p 0.1502
- 2026-12-03 00:05:03 UTC: signatures and robustness done
- 2026-12-03 00:07:49 UTC: placebo done
- 2026-12-03 00:07:50 UTC: registry done: N_eff 16.15 (227 prior: 15.94); StepM rejects chosen False; DSR 0.098; PBO 0.172
- 2026-12-03 00:07:56 UTC: reported diagnostics done; phase shifts next
- 2026-12-03 00:07:59 UTC: phase shifts done; gate calibration next
- 2026-12-03 00:12:47 UTC: gate calibration done: false adoption 0.037
- 2026-12-03 00:12:47 UTC: run complete in 500.4 s: not adopted on dev; gates a_t_ge_1 pass, b_spa_le_0_05 fail, c_signatures fail, d_25bps_and_delay pass, e_registry fail
