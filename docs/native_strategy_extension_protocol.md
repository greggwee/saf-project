# Native-return source check and reserved 2026 extension

This supplement is recorded after the original strategy study's 2023-2025
results were observed, but BEFORE computing any strategy outcomes for 2026.
It does not replace the frozen primary result or create a new preferred variant.

Newly retrieved team files contain CRSP daily total returns, CRSP's S&P 500
universe value-weighted total-return index, and Fama-French daily/monthly returns
through September 2026. The corrlib archive ends at June 2026. This makes a
six-month extension possible without downloading a different set of companies.

Keep exactly the same20 companies as the original cached sample, plus the same
eight-company sensitivity subset. Preserve actual PERMNOs and native forecasts.
Use CRSP dlyret directly, not a price-only return. Do not drop held names or fill
missing observations. Native FF mktrf/rf are decimal returns, not percentages.

Apply all four declared strategy families, both63/252-session volatility windows,
and0/5/10bps costs unchanged. Use the same10% risk target,25% optimized stock cap,
5% momentum tracking-risk budget and12-1 signal. No parameter is selected on2026.

1. Source check:2023-01..2025-12, using native stock returns instead of cached
   Yahoo prices. This is provenance robustness, not a fresh holdout.
2. Forward extension:2026-01..2026-06, with prior history available for signals
   and volatilities. Each period starts independently in cash and executes after
   the first next-month close. Report all outcomes, including losses.

The native benchmark is a hypothetical tracker of CRSP's S&P500-universe total
return index (vwretd), NOT actual SPY trading. Its costs use the same simplified
proportional model. Index tracking and a tradable ETF can differ. Stock-strategy
comparisons keep the same underlying native stock return series across methods.

Prior producer full-period forecasting summary statistics throughJune2026 have
already been seen. Allocation strategy outcomes for2026 have not. Thus2026 is
reserved from this strategy-design exercise, not proof that the upstream model
was selected without reference to those forecast scores.

Six months is too short for a robust Sharpe comparison; report annualization
as descriptive only. Do not bootstrap the six-month interval using the main
suite's12-month minimum, or pool it with earlier months to seek a better score.
The fixed survivor universe and upstream timing audit remain limitations.

Full-universe backtests remain separate: native coverage checks already found
missing forecast pairs and insufficient pre-origin return histories. Do not
silently fill those pairs, screen on future availability, or call this20-stock
extension a complete point-in-time S&P500 evaluation.
