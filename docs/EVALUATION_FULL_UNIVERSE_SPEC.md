# Full-universe evaluation: integration specification

This evaluation connects the team's saved **next-month corrlib correlation forecasts** to four tests: correlation accuracy, equity-premium prediction, market/cash timing, and global minimum variance (GMV) portfolios. It does not retrain corrlib or choose a new forecasting model.

The security universe comes from the supplied archive **separately for every month**. The current archive contains approximately 489–501 PERMNOs per month, rather than a fixed list of 20 stocks or an artificially fixed 500 names. A stock is retained even if it later leaves the index or has a short return history. All competing methods use the same monthly securities. The archive's security selection and date labels are taken as supplied; this evaluation does not independently establish that the upstream model archive was available in real time or that its membership construction was point-in-time correct.

**Observed archive-selection limitation:** SVB (PERMNO 11786) and Signature (90090) appear in February 2023 forecasts but are absent from March forecasts before their March failures. Accepting this archive availability can understate crisis exposure. This is a conditional evaluation of the supplied archive, not an independently validated point-in-time S&P 500 replication. The downstream ledger's handling of delistings cannot restore a security already absent from the upstream forecast universe.

## Shared input and timing contract

### Forecast archive

Pass a folder containing `year=YYYY/*.parquet`, or a corrlib run folder containing that archive. One row represents one **observed unordered stock pair** for one forecast month:

| Field | Meaning | Required format |
|---|---|---|
| `month` | Month when the forecast and capitalizations are available | Calendar month or month-end date |
| `target_month` | The following month being forecast | Exactly `month + 1 month` |
| `i`, `j` | The two securities' true CRSP PERMNOs | Distinct positive integers; these are identifiers, not matrix positions |
| `corrlib` | The team's forecast of the pair's next-month correlation | Finite number in `[-1, 1]` |
| `target` | The subsequently realized intraday correlation used for evaluation | Finite number in `[-1, 1]` |
| `cap_i`, `cap_j` | Market capitalizations known at the origin month | Positive, in a common unit; one consistent value per stock/month |

For example, a row with `month=2019-12-31` and `target_month=2020-01-31` is a forecast formed using December information for the realized January outcome. The later `target` is an evaluation label; it never becomes an input to corrlib's tradable portfolio or the return-prediction regression at that origin.

Reversed duplicates, self-pairs, missing forecasts, invalid correlations, inconsistent stock caps, and incorrect forecast horizons raise errors. A missing pair is different from a pair whose correlation is zero. Part 1 scores only observed target pairs, with the same pair mask for every method. Any absent matrix cells needed by Part 4 are filled from a causal benchmark and counted in the audit; they do not become additional Part 1 observations.

### Supporting return data

| Input | Required fields | Purpose |
|---|---|---|
| Native CRSP stock daily partitions, `crsp_dsf_v2_YYYY.parquet` | `dlycaldt`, `permno`, `dlyret`, `dlyretx`, `dlyprc`, `dlycumfacpr` | Estimate causal benchmark correlations/volatility and validate cumulative-return valuation bridges |
| CRSP S&P 500-universe daily index file, `crsp_dsp500_v2.parquet` | `caldt`, `vwretd`, `sprtrn` | Common session calendar and market/cash total-return proxy; `sprtrn` is retained separately as a price-only comparator |
| Native monthly stock partitions, `crsp_msf_v2_YYYY.parquet` | `permno`, `mthcaldt`, `mthret` | Check that observed daily returns compound to the source monthly total return |
| Native delisting file, `crsp_stkdelists.parquet` | `permno`, `deldlydt`, `delret`, `delistingdt`; optional action/payment/successor fields retained in audit | Confirm the already included final CIZ return before moving terminal holdings to cash |
| Native monthly Fama–French factors | `date`, `mktrf`, `rf` | Part 2 excess-return outcome and realized risk-free cash return |

The monthly stock and delisting files are needed to reproduce this run's verified accounting treatment. Without supporting proof, a missing held-stock return stops evaluation. The committed `data/universe/sp500_pit_identifiers_segments.csv` supplies the separate descriptive membership audit; its differences never screen the investment universe.

All return fields are **decimal simple returns**: `0.01` means 1%. The native Fama–French data are already decimal and must not be divided by 100 again. `mktrf` is already an excess return. Its total market return, when required by an existing interface, is `mktrf + rf`.

The CRSP `vwretd` series is a **S&P 500-universe index proxy**, not a traded SPY ETF. The Part 2 Fama–French market and Part 3 index proxy are different return series. This basis difference must be acknowledged when interpreting the trading results.

### Common causal benchmarks

For each origin, take the latest 252 exchange sessions through that origin month-end. Use all securities in that month's forecast universe. Demean each stock using its available observations, represent unavailable demeaned observations by zero in the estimation design, and normalize each nonconstant column to unit length. The resulting Gram matrix is positive semidefinite. This is an estimation convention for incomplete histories; it does not insert zero investment returns into the backtest.

The two benchmark correlation matrices are:

- **`shrinkage`**: `(1 − lambda) × Gram + lambda × identity`, with the Ledoit–Wolf coefficient estimated from the same past-only standardized, mean-imputed design. The coefficient is estimated for the stocks with usable correlation histories and applied to the full matrix; independent-prior names retain unit diagonal and zero off-diagonal entries. This is shrinkage on that standardized design, not unmodified Ledoit–Wolf covariance estimation on a balanced panel of raw returns. Each month's coefficient is saved in the risk diagnostics. A fixed coefficient remains available as an explicit alternative setting; the primary run uses the adaptive estimate.
- **`pca5`**: retain the five largest eigencomponents of the Gram matrix and add a diagonal residual so each stock still has unit variance. This is a statistical factor benchmark, not a fundamental factor model.

A stock with fewer than two available observations or no observed variation receives an independent correlation prior. Diagnostics record these stocks. Neither benchmark is fitted to future evaluation losses. The main direct-accuracy reference is `shrinkage`; its default configuration is `shrinkage=None`, meaning estimate the Ledoit–Wolf coefficient causally rather than use a fixed percentage.

## 1. Correlation forecast accuracy

### High level

Compare each model's predicted pair correlations with the supplied realized correlations in the following month. This answers: **did the new method forecast relationships more accurately?** It does not require a trading strategy.

### Inputs =

- Every native forecast/target pair from the archive, including its origin and target months.
- The same-month `shrinkage` and `pca5` forecasts constructed from past daily stock returns.
- The benchmark name, currently `shrinkage`.

### Outputs =

- `monthly_accuracy`: one row per model/month, with observed pair count, MSE, RMSE, MAE, signed bias, average forecast, and average realization.
- `accuracy_summary`: one row per model, with months, distinct pairs, pair-month count, aggregate errors, and relative MSE improvement against shrinkage.
- `pair_accuracy`: one row per model/distinct pair, aggregating that pair's observed months.
- `calibration_bins`: forecast and realized averages in ten fixed correlation bins spanning `[-1, 1]`, with sample counts.
- A month-block bootstrap comparison and report figures of accuracy over time and calibration.

The current archive supports 138 target months, January 2015–June 2026. Accuracy uses all these months because it does not need to train an ERP regression first, and separately reports the common January 2020–June 2026 period. The unsuffixed accuracy tables use this 78-month common period; tables ending `_all_months` use the 138-month history. Pair diagnostics, calibration, and bootstrap comparisons use the common period.

An output row has the structure `model, target_month, n_pairs, mse, mae, bias, rmse, ...`. For a complete 500-stock month, `n_pairs` is `500 × 499 / 2 = 124750`. These are unique off-diagonal pairs; the diagonal and mirrored duplicates are excluded.

### Detailed approach

1. Read one target month at a time and validate the native pair contract.
2. Estimate the two benchmark matrices from information through the origin month. Look up their forecasts at exactly the native `i, j` pairs.
3. For each method and observed pair, calculate `error = forecast − target`, its square, and its absolute value.
4. Average those errors across the observed pairs within each month. All methods use the same pair set for that month.
5. Average monthly MSE, MAE, and bias **equally across months**. Overall RMSE is the square root of average monthly MSE; it is not the average of monthly RMSEs.
6. Calculate relative accuracy as `1 − model_MSE / shrinkage_MSE`. Positive values favor the model; negative values favor shrinkage. This is a forecast-loss comparison, not an investment return.
7. Accumulate per-pair counts and loss sums, plus fixed-bin calibration sums, while streaming. The complete pair-month archive is not expanded into a large long table.
8. For approximate uncertainty, resample contiguous month blocks after aggregating pairs within each month. The defaults use 12-month circular blocks and 2,000 bootstrap repetitions, with seed 2026. Pair errors sharing a stock are not treated as independent observations.

### Assumptions and changes to consider

The archived realized correlation is an estimated intraday quantity, not an observable true population parameter. The trailing daily-close benchmarks and trained corrlib use different sampling frequencies, estimation horizons and inputs. Consequently, this comparison cannot isolate forecasting architecture or prove superiority to all covariance estimators. A loss improvement does not guarantee improved portfolio returns. Sharpe ratios do not apply to these correlation errors.

Scaling from 20 to approximately 500 stocks is automatic: use the archive's monthly identifiers and stream its full pair set. Do not filter to stocks with complete future histories. Benchmark estimation choices and the target measurement frequency can be changed later, but competing methods must keep the same observed targets and pair mask.

## 2. Equity risk premium prediction

### High level

Turn each correlation matrix into a single average-correlation predictor, then test whether that predictor helps forecast the next month's market excess return. This is a correlation-based predictive regression motivated by the paper. It is **not a claim to reproduce every specification in the paper**.

### Inputs =

- The validated forecast pairs for `corrlib`, `shrinkage`, and `pca5`.
- Origin-month stock market capitalizations.
- Native monthly Fama–French `mktrf` and `rf` in decimal units.
- At least 60 completed training months before the first tested target month.

### Outputs =

- A monthly regression dataset: `asof_month`, `target_month`, `n_pairs`, each model's `_ew` and `_vw` predictor, `market_return`, `risk_free_return`, and `market_excess_return`.
- Descriptive full-sample regression coefficients, HAC t-statistics, and adjusted R-squared.
- Walk-forward forecasts: predictor name, origin/target month, training cutoff/count, fitted intercept/slope, predicted excess return, historical-mean forecast, and realized excess return.
- Forecast MSE and out-of-sample R-squared against the historical-mean excess-return forecast.

For example, `corrlib_vw` is one monthly number summarizing all available forecast pairs using capped capitalization weights. `predicted_excess_return=0.01` would mean a predicted 1% monthly market return **above cash**; this is an illustrative interpretation, not a reported result.

### Detailed approach

1. For each model/month, calculate EW average correlation by averaging its observed unique-pair forecasts.
2. For VW aggregation, collect one capitalization per distinct active stock. Cap stock caps at that month's 90th percentile **before** multiplying pair caps.
3. Give pair `(i,j)` a weight proportional to `capped_cap_i × capped_cap_j`, normalized across the observed pairs. Use these same pair weights for every model.
4. Produce six predictor series: three methods, each with EW and VW aggregation. Use only forecasts and origin caps here; the later realized correlation is not used.
5. Join the following month's Fama–French excess return by `target_month`. Join the observed RF separately for later return accounting.
6. Estimate `next_month_excess_return = intercept + slope × average_forecast_correlation` separately for each predictor.
7. For the tradable forecast, use an expanding training history of completed target outcomes. Refit coefficients at the first tested observation in each calendar year, then hold them fixed for that year. Start with at least 60 training months.
8. Generate a separate historical-mean forecast using only completed months; update that mean monthly.
9. Compare predicted versus realized excess returns. `OOS R² = 1 − forecast_MSE / historical_mean_MSE`.
10. Separately estimate full-sample regressions with HAC standard errors using six lags. These describe association; they are not the walk-forward trading signal.

With January 2015–June 2026 correlation history, 60 training months support a common tested period of **January 2020–June 2026: 78 months**.

### Assumptions and changes to consider

The regression has one correlation predictor and an intercept. Macroeconomic controls, other paper-specific predictors, and alternative refit schedules are not silently included. Changing the target market return, training window, capitalization cap, controls, or refit schedule changes the experiment and must be documented. RF is the observed French monthly series, not an assumed constant.

Part 2 produces return forecasts, not investment returns, so it has no standalone strategy Sharpe ratio. Part 3 reports the Sharpe ratios obtained when those forecasts drive actual allocations. The full monthly universe is already supported; no 500-stock code change or survivor selection is needed.

## 3. Market/cash allocation strategy

### High level

Use each model's **EW-based** Part 2 return forecast to choose how much to hold in the market index proxy and how much to leave in cash. This answers: **does the correlation-based return forecast improve a simple investment decision?** Part 2 reports both EW and VW return-forecast accuracy; the current Part 3 strategy consistently uses EW for all three models.

### Inputs =

- Part 2 walk-forward excess-return forecasts from `corrlib_ew`, `shrinkage_ew`, and `pca5_ew`, with their recorded training cutoffs.
- Daily CRSP S&P 500-universe `vwretd` returns, including sufficient past history for volatility estimation.
- The monthly French RF series for realized cash accrual.
- Common settings: risk aversion `3`, 252-session variance history, 21-session monthly variance approximation, 5 basis points per dollar traded.

### Outputs =

- Monthly decisions with signal/execution dates, forecast return, forecast market variance, and target market weight.
- Daily holdings/NAV, gross and net return, cash return, traded amount, and fees for every strategy.
- A performance table with net CAGR, annualized volatility, excess-return Sharpe ratio, maximum drawdown, annual traded notional, and ending wealth. Gross returns remain available in the daily ledger.
- A cumulative-wealth comparison against the same historical-mean allocation rule, market buy-and-hold, and cash.

The reusable timing interface retains a legacy column name, `target_spy_weight`. In this run that field is the **CRSP index proxy allocation**, not evidence that SPY ETF prices/returns were used. Downstream reports should label it as the market/index weight.

### Detailed approach

1. At each origin month-end, read the ERP forecast already fitted using completed outcomes.
2. Estimate the index's daily sample variance from the last 252 available sessions through that date. Multiply by 21 to obtain the assumed next-month variance.
3. Set `market_weight = clip(predicted_monthly_excess_return / (3 × monthly_variance), 0, 1)`; put the remainder in cash. Negative expected premiums imply no market allocation; sufficiently large positive premiums imply 100% market allocation.
4. Apply the identical rule to the historical-mean ERP forecast. Buy-and-hold and cash are additional fixed-allocation references.
5. Execute at the **next trading session's close**. The newly chosen holding earns returns after that close; it does not earn that session's already-realized return.
6. Carry positions between monthly decisions, allowing weights to drift. Charge 5 bps on dollars actually bought or sold, including initial entry, using the same assumptions for every strategy. There is no forced liquidation or exit fee at the end of the sample.
7. Accrue cash using equal compounded daily RF returns within each calendar month: `(1 + monthly_RF)^(1 / sessions_in_month) − 1`.
8. Calculate performance on the common January 2020–June 2026 period.

### Assumptions and changes to consider

This is an index/cash experiment using a CRSP index proxy. It assumes the index return can be obtained at the modeled trading cost; actual ETF fees, tracking error, spreads, and financing can differ. The RF spread uses a monthly realized rate for daily accounting; it does not imply the full month's rate was known at the signal date. The 21-day variance conversion, risk aversion, and proportional 5 bps fee are explicit initial assumptions. They should be checked against the intended implementable instrument and cost model.

Sharpe is `sqrt(252) × mean(daily_net_return − daily_RF) / sample_std(daily_net_return − daily_RF)`. Annual volatility uses daily net returns times `sqrt(252)`. Cash can have an undefined Sharpe because its excess-return variance is zero; this should appear as missing rather than an artificial zero or infinity.

The stock universe enters through Part 2's average-correlation predictor. Part 3 does not independently trade 500 individual stock positions.

## 4. Global minimum variance portfolios

### High level

Use each correlation forecast to build the lowest predicted variance portfolio of that month's securities, without an expected-stock-return or momentum signal. Hold the other risk and trading assumptions fixed so the main change is the correlation matrix.

### Inputs =

- The full monthly forecast universe and three correlation matrices.
- Past native daily stock returns for a common volatility estimate.
- Subsequent stock total returns for valuation and hindsight diagnostics.
- French RF, common execution/cost settings, and portfolio constraints.

### Outputs =

- Monthly stock target weights for `corrlib`, `shrinkage`, `pca5`, and equal weight.
- Two explicitly labeled hindsight oracle allocations, kept separate from tradable methods.
- Covariance/optimization diagnostics, including repairs, missing-pair fills, variance priors, and solver constraint/optimality checks.
- Daily return/NAV, cash, turnover, and fee ledgers.
- Common-period performance including realized annual volatility, excess-return Sharpe, CAGR, maximum drawdown, and turnover; covariance forecast quality can also be examined separately from profitability.

### Detailed approach

1. Read that origin's securities from the archive, without looking ahead to which stocks survive or have complete future data.
2. Build the three correlation matrices in the identical stock order. Keep the supplied corrlib values on observed pairs. Fill any absent forecast cells from the origin-available shrinkage matrix and report how many cells were filled. These filled cells are not scored as additional realized targets in Part 1.
3. Estimate each stock's daily sample variance using its available observations in the last 252 common exchange sessions. Require at least 20 observations and a positive variance; otherwise use the median variance of adequately observed stocks in the same origin universe. Record every fallback.
4. Annualize the common variance vector by multiplying by 252. Let `D` be the diagonal matrix of the resulting standard deviations. For each method, construct `covariance = D × correlation × D`.
5. Apply any required symmetry/positive-semidefinite repair for optimization and record it. Direct forecast accuracy continues to score the original supplied forecasts, not their repaired portfolio versions.
6. Solve `minimize w' covariance w`, subject to weights summing to 1 and `0 ≤ each stock weight ≤ 0.25`. These are fully invested, long-only targets with a 25% single-name cap at rebalancing; subsequent market moves can make realized weights drift. There is no expected-return input.
7. Build an equal-weight portfolio using the same monthly universe.
8. Separately construct two hindsight oracles:
   - `oracle_correlation`: use the supplied next-month intraday `target` correlations, fill absent cells with the causal shrinkage matrix, apply the same correlation repair, and combine with the **same past-estimated stock volatilities** as the tradable methods. This isolates the benefit of knowing the later realized correlation label.
   - `oracle_full_cov`: calculate the following month's daily accounting-return covariance and multiply by 252. For a stock that settles during the month, its post-settlement path earns the common cash RF. Use this raw future covariance without adding a diagonal ridge or applying the unit-correlation repair used for the other matrices. This uses future correlations and future volatilities.
   Both oracles obey the same weight constraints and trading ledger. They are unattainable diagnostic comparisons, not deployable strategies or guarantees of maximum return/minimum after-cost drawdown. The correlation oracle's intraday target plus past stock volatilities is not perfect daily-risk information. With roughly 20 sessions and approximately 500 stocks, the future daily covariance is rank deficient and can admit zero-sample-variance portfolios. The solver supports singular positive-semidefinite covariance matrices and certifies its solution; the hindsight result must be interpreted in light of this sample limitation.
9. Execute monthly decisions at the next session's close and use a daily self-financing ledger with the same 5 bps trading cost. Carry existing holdings until their scheduled trade; weights drift with returns.
10. Include native CRSP CIZ terminal total returns once when a security delists, then retain its liquidation value in cash without an invented extra settlement trade/fee. Do not add `DelRet` a second time or delete the name retrospectively. If a scheduled new position is already terminal or has no observed execution return, reserve that target weight in cash rather than redistributing it to survivors. The narrowly verified cumulative-price gap bridges are valuation adjustments only; missing raw returns remain missing in signal/risk estimation, and every bridge is audited. Unexplained gaps in returns on an actually held stock stop the run.
11. Report all methods on the common January 2020–June 2026 period. Treat realized volatility as the central GMV outcome, with Sharpe, net return, drawdown, and turnover as additional outcomes.

### Assumptions and changes to consider

The volatility vector is deliberately identical across methods. This isolates the effect of forecast correlation rather than comparing different correlation-plus-volatility systems. Its sample window, minimum history, annualization, and median variance prior are initial choices to revisit. The independent history prior, missing-pair fills, positive-semidefinite repair, fixed position cap, costs, delisting treatment, and valuation bridges must remain visible in the report. Merger stock/mixed consideration is assumed liquidated at CRSP's final marked value and then earns cash RF. No forced sample-end liquidation/exit cost is charged.

A statistical factor model is useful at this scale and is included as `pca5`; it is not a mathematical requirement for optimizing 500 stocks. The scalable solver handles each supplied monthly universe directly and verifies feasibility/optimality. No hard-coded 20-stock dimension needs changing. A lower concentration cap or additional sector/turnover constraints can be added later, but they must apply to every competing method and remain feasible for every monthly universe.

## Running and interpreting the complete evaluation

The entry point is:

```bash
python analysis/run_full_universe_evaluation.py \
  --predictions /path/to/prediction/archive \
  --crsp-dir /path/to/native/crsp \
  --ff-monthly /path/to/ff_factors_monthly.parquet \
  --out /path/to/results \
  --pdf /path/to/full_universe_results.pdf
```

By default, the data-loading end date is inferred from the last forecast target month's end. An explicit `--end` can override it when needed; the return history must still cover every target month being evaluated. A fixed shrinkage coefficient can be selected explicitly, but the primary configuration estimates the past-only Ledoit–Wolf coefficient automatically.

Keep the archive and return data outside version control. Use a fresh output folder: the runner refuses to overwrite a previous experiment. The CSV files are the machine-readable results for the report; the PDF is a readable view of those same results.

### Exact numerical output files

| Section | Files written in `--out` |
|---|---|
| 1: full-history accuracy | `accuracy_summary_all_months.csv`, `monthly_accuracy_all_months.csv` |
| 1: common-period accuracy | `accuracy_summary.csv`, `monthly_accuracy.csv`, `pair_accuracy.csv`, `calibration_bins.csv`, `loss_difference_intervals.csv` |
| 2: equity-premium regressions/forecasts | `monthly_dataset.csv`, `premium_regressions.csv`, `premium_predictions.csv`, `premium_scores.csv` |
| 3: market/cash strategy | `market_decisions.csv`, `market_daily.csv`, `market_summary.csv` |
| 4: stock GMV portfolios | `gmv_targets.csv`, `gmv_daily.csv`, `gmv_summary.csv`, `covariance_diagnostics.csv`, `optimizer_certificates.csv` |
| Common universe/risk/accounting audit | `universe_coverage.csv`, `risk_input_diagnostics.csv`, `source_accounting_events.csv`, `portfolio_accounting_events.csv` |
| Descriptive upstream membership audit | `universe_selection_monthly.csv`, `universe_selection_exceptions.csv`; summary inside manifest when repository membership reference is available |
| Provenance/settings | `manifest.json` |

The manifest records configuration, models/benchmark, date coverage, actual minimum/maximum stock count, matrix-fill and variance-prior counts, accounting assumptions, source hashes, evaluation-code hashes, and the Git revision/working-copy status. Keep it with any tables used in the report. The `--pdf` argument selects the separate readable PDF destination.

Changing the archive automatically changes the monthly asset/pair universe. Replacing only the correlation method requires preserving the origin/target date contract, true stock identifiers, capitalization consistency, and the identical evaluation sample across methods. Replacing the source's realized target or return convention changes what is being measured and must be a documented change.

The available history and earlier strategy results have already been inspected. The present comparisons are **exploratory historical evaluations**, not a new untouched holdout or independent proof of profitability. A method can improve correlation loss and still fail to improve ERP forecasts or portfolio performance; report each section's answer separately. Do not retune the strategy on these same results and then label the tuned result as an independent out-of-sample discovery.
