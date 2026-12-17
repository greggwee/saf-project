# Post-result research robustness protocol

These diagnostics extend the already inspected full-universe research. They are retrospective checks, not a new untouched holdout, a replacement primary strategy, or a way to select favorable periods. The original five-basis-point net Sharpe comparisons retain their original definitions. Every supplied strategy, benchmark, year and diagnostic is reported, including unfavorable results.

## Inputs and shared validation

Inputs are daily executed ledgers with `date,strategy,net_return,risk_free_return` and native monthly Fama-French `date,mktrf,smb,hml,umd,rf`. Dates are timezone-naive exchange-session dates; returns and factors are already decimals. Strategy names use `family__model`, with `__corrlib` identifying the candidate in a family. Controls may have names without this separator.

All strategies must share exactly the same dates and date-specific RF. No silent calendar intersection, factor-month dropping or complete-case strategy selection is allowed. Compounded daily RF must match native monthly RF. The upstream source-universe limitation, including omitted securities before some adverse events, remains unresolved by these diagnostics.

## Four-factor retrospective attribution

Compound the original net daily returns within each month. For each portfolio, subtract that month's compounded ledger RF exactly once, then regress the resulting monthly excess return on an intercept, market excess return, SMB, HML and UMD. Native factor RF validates the funding return; it is not subtracted a second time.

Fit every strategy and every matched within-family Corrlib-minus-benchmark return spread. The spread is `monthly_return_core - monthly_return_benchmark`; RF cancels. Report all four loadings, monthly alpha, their normal 95% Bartlett/Newey-West HAC intervals with six monthly lags, and adjusted R-squared. Annual alpha and its limits use the arithmetic convention `12 * monthly intercept`, not compound return. Do not annualize factor loadings. Constant excess-return controls have undefined t statistics and adjusted R-squared and are explicitly labeled.

This explains retrospective factor exposures. It does not establish causal model alpha, a tradable forecast of factors, or independently validated out-of-sample alpha. The many portfolio/spread coefficient intervals are descriptive and are not adjusted into confirmatory discoveries.

## Performance across time

Show every calendar year's actual compounded net return, observation count, annualized volatility and net excess Sharpe. Incomplete calendar years are labeled, particularly the final partial year. Also report the fixed periods 2020-2022 and 2023 onward, in addition to the whole supplied sample. No period is chosen after observing which performs best.

Leave one calendar year's daily observations out at a time and recompute net excess Sharpe and volatility, plus every matched Core-minus-benchmark Sharpe difference. Preserve the actual historical holdings and fees; never rerun/reset the portfolio at a year boundary. Excluding a year produces a descriptive sensitivity sample, not a new investable stitched path. Consequently, no leave-one-year-out NAV or drawdown is presented.

## Dependence and multiple-comparison sensitivity

For the original six comparisons (three new strategy families, Corrlib versus Ledoit-Wolf and PCA5), repeat paired circular month-block intervals using 6-, 12- and 18-month blocks, 5,000 draws and seed 2026. Resample the same dates for both methods. Preserve the original 12-month primary setting, report every block setting, and do not select whichever interval excludes zero.

Each block setting reports nominal 95% intervals and the existing approximate Bonferroni familywise-95% Sharpe intervals for the six original comparisons. This is a dependence diagnostic grid, not three additional independent primary analyses. Extra matched-frequency benchmark comparisons remain diagnostic; these intervals do not adjust for them, the factor regressions, all prior strategy searches or earlier inspection of the history. Extreme adjusted percentile tails remain noisy with a short monthly sample.

## Code and output contract

`run_research_robustness(daily, factors)` in `saf/evaluation/research_robustness.py` returns:

- `factor_summary`, `factor_coefficients`, `monthly_portfolio_returns`;
- `calendar_year_stability`, `fixed_period_stability`, `leave_one_year_out`, `leave_one_year_out_comparisons`, `monthly_return_validation`;
- `bootstrap_block_sensitivity`.

The caller writes these tables and records source hashes and settings in its manifest. `four_factor_diagnostics`, `period_stability` and `block_length_sensitivity` can also be used separately. Existing risk/strategy modules are reused without changing portfolio construction. Source data, detailed numerical results and reports remain local; reusable code, tests and this protocol may be published under the authorized workflow.
