# Corrlib evaluation integration: validation

Checked 2026-12-04 on `feature/testing-stage-corrlib`, based on current main
`e40e7c9`. This is independent of the unmerged v3.1 model-upgrade PR; the adapter
reads its shared archive format too.

## Checks completed

- Full repository suite: **185 passed, 6 skipped** with model extras installed.
- Focused evaluation tests: **40 passed**.
- The actual corrlib writer feeds the native adapter and all four sections in an
  integration test with noncontiguous PERMNO-like IDs.
- The existing tiny model-run integration test now checks that selected-model,
  HAR, persistence and sector-block forecasts are exported together.
- New tests cover ID preservation, asset/month filtering, missing benchmark
  errors, incomplete origin-universe rejection, market/RF percentage units,
  rejection of HMM correlation inputs as returns, oracle separation, and future
  price changes leaving earlier placeholder forecasts unchanged.
- A cached-price example produces all 17 result tables, input snapshots, source
  hashes, settings, a six-page PDF and sample labelled correlation matrices/weights.
- Lint and formatting passed for the evaluation package, its tests and the thin example runner.
- The six-page comparison and ten-page specification PDFs were rendered and checked visually.

The six skips are optional legacy corrforecast parity/real-run checks without
that separate runtime/run. The upstream model tests emit many numerical-backend
RuntimeWarnings on this Apple Accelerate environment, plus an upstream pandas
FutureWarning; the tests pass. The evaluation's finite-input correlation repair
checks its output and handles the known spurious matmul flags locally.

Environment: Python 3.12.14, NumPy 2.2.6, pandas 2.2.3, SciPy 1.18.1,
statsmodels 0.15.0, pyarrow 26.0.1 and ReportLab 4.4.9. Each run manifest records
installed evaluation-library versions and source/input hashes.

## What the real-price example establishes

The local cache contains adjusted Yahoo Finance stock prices (2005-11 through
2025-12), SPY prices (2014-11 through 2025-12), and French monthly market/RF
returns (2006-01 through 2025-12). The original downloads are retained, not
refreshed. Twenty previously chosen companies form a fixed exploratory sample.

A mock corrlib archive is built from two forecasts known at each origin:
previous-month realized daily correlation and an EWMA of past monthly
correlations with fixed alpha=0.25. The native adapter reads it and runs all four
sections over 2016-2025, after separate 2006-2015 premium-training history. There
are 190 pairs per month and 120 common final test months. Real historical RF is
used; absent historical caps give EW-only predictors.

This demonstrates interface integration and portfolio accounting on real
returns. It does not measure the team's trained model. Numeric example IDs are
artificial and mapped to tickers; they are not actual PERMNOs. Daily-close
correlation targets approximate, but do not reproduce, the intraday target.
The fixed surviving sample and vendor vintage are not a PIT S&P 500 study.

## Reproduce

```sh
python -m pip install -r requirements-evaluation.txt
python -m pip install -e '.[model]' pytest ruff pypdf
python -m pytest -q --disable-warnings
ruff check saf/evaluation tests/test_evaluation_*.py analysis/run_evaluation_example.py
ruff format --check --line-length 100 saf/evaluation tests/test_evaluation_*.py analysis/run_evaluation_example.py
python analysis/run_evaluation_example.py \
  --stock-prices path/to/adjusted_daily_close.csv \
  --spy-prices path/to/spy_adjusted_daily_close.csv \
  --market-returns path/to/monthly_market.csv \
  --output-dir artifacts/corrlib_price_example_01
python -m saf.evaluation.specification --output artifacts/evaluation_spec.pdf
```

No data are committed. The price example needs the three existing cached source
files. Full model dependencies are needed for upstream model tests, not to read
forecasts or run the four evaluations. Use an empty output directory.

## Remaining work

The actual corrlib archive has now arrived and a real slice has been evaluated
as recorded below. HAR/other producer benchmark forecasts are still absent.
Rerun only `evaluate` from saved model windows if a direct HAR comparison is
required. Full-scale work still needs compatible delisting-inclusive stock
returns, market/RF, adjusted SPY and point-in-time origin eligibility.

Full PIT entry/exit treatment, delisting/merger settlement, and long-history
500-stock memory/runtime remain unvalidated. Upstream rows dropped for missing
future targets require an origin-eligibility audit. The six-page PDF supports
two selected methods; CSV evaluation can compare more. Macro controls are not
implemented in the new ERP regression. No settings were selected to maximize
this example's test-period Sharpe.

## Shared run handoff checked 2026-12-05

The provided Drive run was downloaded and inspected: 13 summary files, no
pair-level parquet forecasts or matrix arrays. Its 138 native monthly loss rows
map from origins 2014-12..2026-05 to targets 2015-01..2026-06. Recomputed EW
relative R2 agrees with every full-period row in the producer's `oos.csv`.
The actual summary-only accuracy report is two pages and was checked visually.
Parts 2-4 were not run from those aggregate files.

The code now distinguishes summary-only inputs from pair archives and can export
an explicit small asset subset from the producer's stored window forecasts
without refitting. It marks unfinished exports and rejects them downstream.
An integration test compares a real synthetic WindowResult export against the
original corrlib writer, including IDs, targets and forecast values. Additional
tests check summary metric/date alignment, inconsistent-run rejection, unavailable
model rejection and preservation of exact stored forecast values after subsetting.

Full updated suite: **192 passed, 6 skipped**. Seven new handoff/summary tests
passed separately. Lint/format checks passed for the changed evaluation package,
its tests and the two thin scripts. The existing upstream numerical-backend
warnings remain as described above. Original downloaded data files and private outputs
remain outside Git; only code, tests and generic handoff instructions are staged.

See [shared_run_handoff.md](shared_run_handoff.md) for the missing forecast contract
and an eight-stock export command for the producing model environment.

## Actual prediction records connected 2026-12-05

The subsequently added `predictions` folder contains 23 parquet files with
138 target months (2015-01..2026-06). Schema inspection found native month,
target_month, i/j PERMNOs, target, cap_i/cap_j, window and **corrlib only**.
HAR is absent. No model fitting or model-pickle loading was needed.

All 28 pairs of the eight previously specified stocks are complete in all 138
months, without missing forecasts, targets or caps. The actual-model example
preserves those stored forecast/target values exactly. Its explicit local
persistence baseline uses the immediately preceding archived target, never a
future observation, a stale row shift, or an invented HAR estimate. Initial
January 2015 is excluded from both methods because December 2014's target is
absent. Cached returns cap the selected history at 2025-12. The 2021-2025 common
test leaves at least 60 earlier months for annual-refit ERP training.

The four sections completed with 17 CSV tables, normalized source snapshots,
hashes/configuration, actual ticker/PERMNO mapping and a six-page report.

| Test | Corrlib | Persistence / comparison |
| --- | --- | --- |
| Pair correlation RMSE, 60 test months | 0.161734 | 0.182554 |
| Pair correlation MSE reduction | 21.51% | Baseline |
| Mean MSE difference, 12-month block-bootstrap 95% interval | -0.007168 [-0.010016, -0.003940] | Corrlib minus persistence |
| ERP EW return forecast OOS R2 vs historical mean | -2.92% | -2.46% |
| ERP VW return forecast OOS R2 vs historical mean | -6.77% | -5.34% |
| SPY/cash net annualized excess Sharpe | 0.259 | 0.389; market hold 0.705 |
| GMV annualized daily-return volatility | 15.285% | 15.151% |
| GMV net annualized excess Sharpe | 0.696 | 0.728 |

This is an exploratory fixed survivor sample with cached adjusted Yahoo prices,
not a full PIT S&P 500 backtest. ERP averages eight stocks, not all market pairs.
Prior-month realized targets are assumed finalized by the origin with no revision
lag. Intraday archived correlation targets and future daily-close covariance
are different measurements. Better pair accuracy in this sample did not improve
the implemented timing results or realized GMV volatility. Settings were held
fixed rather than selected using test performance.

New tests verify exact stored-value preservation, one-calendar-month benchmark
timing, invariance to changes in future targets, rejection of missing previous
pairs, rejection of incomplete fixed matrices, and all-four execution/reporting.
The full suite passed: **197 passed, 6 skipped**; lint/format checks passed. The
existing upstream numerical-backend warnings remain as described earlier.

## Additional strategy study and native data checks

The original four-section results are preserved. Additional maximum-diversification,
equal-weight risk-target and common-momentum/tracking-risk experiments follow a
protocol committed before their 2023-2025 outcomes were calculated. Development
screening and prior visibility of the old eight-stock aggregate are disclosed.
All declared families, 20/8-stock samples, 63/252-session volatility windows and
0/5/10bps cost cases are retained. A stronger daily historical covariance baseline
is reported alongside persistence; no absent HAR forecast is invented.

The 20-stock primary maximum-diversification comparison has net Sharpe
0.393/0.362/0.210 for corrlib/persistence/daily historical. Its Sharpe-difference
intervals include zero. Equal weight and SPY have higher Sharpe in this period.
Momentum's model-relative improvements and the unfavorable GMV/risk-target
comparisons are retained. Factor-adjusted active alpha is not established.

Native CRSP total returns reproduce that comparison closely. A separately
recorded January-June 2026 historical extension applies unchanged rules and
reports actual six-month returns, not annualized CAGR, as its main return measure.
It is retrospective and too short for a robust Sharpe claim. Native index_hold
is a hypothetical CRSP index tracker, not observed SPY ETF execution.

The streaming coverage audit checks every one of the 138 target months without
filling forecasts, dropping names or reading future outcomes. It identifies
incomplete matrices, inadequate past-return histories and missing eligible PIT
members; the full-universe portfolio study remains outstanding.

Final full suite: **299 passed, 6 skipped**. New tests cover independent maximum-
diversification solutions, optimizer constraints and scaling, common momentum
formation/timing, no-lookahead allocations, paired resampling, native input
alignment, decimal RF, strict coverage and factor-attribution identities.
The optimizers also passed independent PSD/stability stress checks. Lint and
format checks pass. The main eight-page report and four-page native supplement
were rendered and checked visually, then combined with section bookmarks.

See [the strategy guide](correlation_strategy_guide.md),
[results](correlation_strategy_results.md),
[frozen original protocol](correlation_strategy_research.md) and
[native supplement protocol](native_strategy_extension_protocol.md).

## Round-two robust allocations

The concentration-controlled GMV, capped equal-risk budgeting, 50/50 capital
anchor and 25% target-adjustment controls are fixed in a separate protocol.
Every available date was already exposed, and the full report labels the
results exploratory. A continuous ledger carries actual holdings, costs and
signal state across reporting boundaries. All earlier results are retained.

Common EWMA/sample volatility estimates, daily correlation, a NumPy Ledoit-Wolf
correlation estimator and a labelled 50/50 forecast ensemble provide stronger
controls. The LW estimator matched the installed sklearn reference to numerical
precision; its diagonal is replaced with common volatilities for this comparison.
The new candidate does not establish universal corrlib superiority. The primary
norm-constrained result is unfavorable; secondary construction gains and stronger
simple/LW references remain visible.

Updated full suite: **375 passed, 6 skipped**. New tests cover convex allocator
solutions/certificates, concentration and risk budgets, moment-based shrinkage,
volatility response, exact past-window alignment, future-data invariance,
ensemble endpoints, target-smoothing state and continuous-ledger period scoring.
Norm-GMV passed 96 extreme PSD stress cases. ERC rejected 11 of 96 artificial
near-zero-risk cases when optimality could not be certified; no unchecked result
was returned. All actual portfolio cases ran successfully. Lint/format passed,
and all eight report pages were rendered and visually checked.
