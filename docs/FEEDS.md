# Do the connector feeds improve model 1?

Run on 2026-12-29. **Short answer: a little, for risk odds only.** The daily open and high help slightly. Volume, the
off-exchange short share and the VIX don't. Nothing here says which way a stock will go.

- The plan was written before any result: `research/feeds/PLAN.md` (sha256 `f811c7e305251e0f...`).
- Scores cover 2025-01 to 2026-11-23. Each year was scored with models fitted only on earlier years, model 1 included.
- **Corrected later the same day.** The first version used model 1's published odds, whose settings had been fitted on data
  that includes 2025 and 2026. Model 1 is now refitted before each test year. The off-exchange direction row had also
  started in July 2023 and now starts in 2025. Every pass and fail stayed the same.
- Bar to pass: t of 3 or more over both years, and the same sign in each year.
- This is a backtest. Nothing is live, and no frozen or locked file was changed.

## What model 1 reads today

- **Robinhood daily bars:** the close and the low. The open, high and volume arrive in the same bar and are dropped.
- **Robinhood earnings dates:** used by the two add-ons (drop odds on report days, and 5-day volatility).
- **Quiver:** nothing.

## Results

"Better than a guess" is the improvement over always quoting the average: log loss for sharp drops, and a volatility error
score (QLIKE) for 5-day swings.

| Unused field | Target | t | 2025 | 2026 | Better than a guess: now, then | Result |
|---|---|---|---|---|---|---|
| Opening price | sharp drop that day, not yet reached at the open | 3.58 | + | + | 6.0%, 26.4% | passes, but see below |
| Opening price | falls 2 or more usual moves after the open | 1.10 | + | - | 5.0%, 5.5% | fails |
| Daily open, high and low ranges | sharp drop next day | 3.43 | + | + | 8.8%, 11.0% | **passes** |
| Daily open, high and low ranges | 5-day swing | 2.83 | + | + | 39.3%, 43.0% | just short |
| Volume | sharp drop next day | 0.11 | - | + | 8.8%, 8.8% | fails |
| Volume | 5-day swing | 2.74 | + | + | 39.3%, 40.4% | just short |
| Off-exchange short share | sharp drop next day | -1.27 | + | - | 8.8%, 8.7% | fails |
| Off-exchange short share | 5-day swing | -1.76 | - | - | 39.3%, 39.3% | fails |
| Off-exchange short share | direction, next 5 sessions | 0.10 | - | + | top minus bottom fifth +0.02% | fails |
| VIX and VIX/VIX3M | sharp drop next day | -0.79 | + | - | 8.8%, 8.1% | fails |
| VIX and VIX/VIX3M | 5-day swing | -1.61 | - | - | 39.3%, 37.8% | fails |

Control: the same three windows built from closes only, which the model already has, reach t 1.76 on drops and 2.34 on
5-day swings. Adding the ranges on top of that control gives t 3.02 on swings.

**The opening price mostly restates a fall that has already happened.** It lifts the odds for the day a lot, but it does
not reliably say how much further a stock falls after the open. That second question is the one a holder can act on.

## Checks on the one useful pass (daily ranges, sharp drop next day)

- **Rebuilt from raw prices with separate code:** t 3.43.
- **Placebo:** ranges shuffled within each name give t -1.03. Ranges 63 sessions old make the odds worse.
- **No look-ahead:** ranges one session older still help (t 2.40).
- **Concentration:** the ten best days supply about 60% of the gain, led by 2025-04-10. Without April 2025, t is 4.30.
- **Size (Brier, better than a guess):** 2025 went from 5.7% to 6.3%, and 2026 from 2.8% to 3.6%.
- **At-risk list:** hardly better. The daily top five dropped sharply 16.1% then 17.1% of the time in 2025, and 14.5% then
  14.5% in 2026.
- **It does not foresee crash days.** On the 29 days with 20 or more sharp drops, it quoted 4.8% instead of 4.6%, and
  32.0% happened.
- **Still wrong after report-day crashes:** 13.6% quoted, 4.0% happened.

**Earnings dates are the most useful feed so far.** They lifted that daily top five from 6.2% to 16.1% in 2025 and from
7.6% to 14.5% in 2026. This test used Yahoo's dates as finally reported, which assumes each date was known in advance.

## Notes

- **Quiver's `get_dark_pool` is FINRA's daily off-exchange file.** The CRDO figures for 2026-12-28 are identical, so its
  history can be downloaded free from FINRA back to at least 2023.
- **Robinhood half-hour bars:** NVDA and CRDO had only filler bars on 2025-12-15, and NVDA had real ones by 2026-03-16.
  That is under a year of history, too short for this test.
- **Quiver news:** MU has one story in 2023 and the next in March 2024. The automatic "why it moved" stories are written
  after the move.
- **Not tested:** analyst ratings (Robinhood returns today's snapshot only), and Congress trades and fund holdings
  (filed weeks after the trade). Insider buying was tested earlier, and all 12 versions had a negative t.
- **Left out on purpose:** option-implied volatility, because the owner dropped options. In the earlier 10-stock test,
  model 1's volatility forecast added nothing reliable once implied volatility was known.

## Rerun

`download_finra.sh`, `dl_yahoo.py` and `earn.py` fetch the data. Then run `prep.py`, `refit.py`, `test.py` and `verify.py`,
each with the same work folder as its argument, from the repository root.
