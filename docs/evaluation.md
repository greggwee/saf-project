# Four evaluations connected to corrlib

The current full-archive workflow is described in
[EVALUATION_FULL_UNIVERSE_SPEC.md](EVALUATION_FULL_UNIVERSE_SPEC.md). It uses
every security in each monthly forecast archive, native CRSP/FF sources,
Ledoit-Wolf shrinkage and PCA benchmarks, and explicit short-history and
corporate-settlement handling. The older examples below remain reproducible.

```sh
python analysis/run_full_universe_evaluation.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --crsp-dir data/evaluation/shared_crsp \
  --ff-monthly data/evaluation/shared_ff/ff_factors_monthly.parquet \
  --out artifacts/full_universe_fresh_run \
  --pdf artifacts/full_universe_fresh_run/report.pdf
```

This evaluates the supplied archive's universe conditionally. In particular,
SVB and Signature disappear from its March 2023 forecasts before their failures;
the archive is not an independently certified PIT S&P 500 replication. Selection
audit tables describe these discrepancies without screening the allocations.

The shared library is `saf/evaluation`. The full specification is
[evaluation_handoff.md](evaluation_handoff.md), with each section's high-level
process, inputs, outputs, calculation steps, assumptions and scaling work.
[The machine contract](evaluation_interface.json) records the fields. The
[validation record](evaluation_validation.md) distinguishes the completed example
from pending full S&P 500 validation.

Install `python -m pip install -r requirements-evaluation.txt`. No model-training
libraries are needed to read forecasts. Run `python -m saf.evaluation.cli --help`.

```sh
python -m saf.evaluation.cli \
  --corrlib-run results/corrlib_15min \
  --models corrlib HAR --benchmark HAR \
  --stock-returns data/evaluation/daily_returns.parquet \
  --market-returns data/evaluation/monthly_market.csv \
  --spy-prices data/evaluation/spy_adjusted.csv \
  --eligibility data/evaluation/origin_eligibility.csv \
  --first-test-year 2020 \
  --output-dir artifacts/evaluation_real_01 \
  --pdf artifacts/evaluation_real_01/report.pdf
```

Native exports live below `<run>/predictions/forecasts/predictions/year=YYYY/`.
The new exporter writes every available model/benchmark column. Older exports
that only contain `corrlib` need separately archived benchmarks for a direct HAR
comparison, or `analysis/run_corrlib.py evaluate` rerun from saved windows.
The explicit `analysis/run_shared_corrlib_example.py` alternative adds a causal
previous-month persistence benchmark; it never calls that benchmark HAR. See
[the shared-run guide](shared_run_handoff.md) for inputs, command and assumptions.
The adapter also accepts `<run>/predictions/year=YYYY/` and a prediction-root
folder directly. Forecast reading never opens model pickles or retrains a model.

`i/j` are direct security IDs, normally PERMNOs. They are not NPY-array offsets.
No legacy resolved config or matrix-store files are needed. Supporting returns
are separate from corrlib's `market_daily.parquet`: that file contains HMM
correlation signals, not actual market returns.

For small runs use `--assets ID...`, `--forecast-start YYYY-MM` and
`--forecast-end YYYY-MM`. Selection is explicit, never based on future return
availability. Native eligibility must describe the intended subset. Read enough
earlier forecasts for the premium regression's separate 60-month training period.
If the archive starts in 2015, trading ordinarily starts in 2020 or later.

Normalized supporting fields:

- Stocks: `date,asset_id,ret`, a wide date/ID file, or native
  `dlycaldt,permno,dlyret`. Simple decimal total returns; no filling occurs.
- Market: `target_month,market_return,risk_free_return`, or monthly
  `month,mkt_excess,rf` / `date,mktrf,rf`. `--market-units percent` explicitly
  rescales BOTH return columns; default is decimal.
- SPY: `date,adjusted_close`, total-return adjusted prices.
- Eligibility: `asof_month,stock`, defined from information known at the origin.
- Optional native `cap_i,cap_j`: historical origin caps. If absent, only EW
  premium predictors are reported; no cap history is invented.

For the fully synthetic mode, omit all external-data options:

```sh
python -m saf.evaluation.cli --output-dir artifacts/synthetic_01 \
  --pdf artifacts/synthetic_01/report.pdf
```

For cached real prices and inexpensive placeholder forecasts:

```sh
python analysis/run_evaluation_example.py \
  --stock-prices path/to/adjusted_daily_close.csv \
  --spy-prices path/to/spy_adjusted.csv \
  --market-returns path/to/monthly_market.csv \
  --output-dir artifacts/real_prices_placeholders_01
```

Stock prices are date plus adjusted-price columns per ticker. The example also
accepts the earlier saved SPY file with `date,SPY`. It writes a native-format mock
archive, normalized return files, explicit fixed eligibility and an ID map, then
reads that archive through the new adapter and runs all four sections. Numeric
demo IDs are artificial, never claimed to be PERMNOs. The two forecasts use only
past observations: previous-month correlation and EWMA(alpha=0.25). Neither is
the trained team model. Real data files are not included in Git.

Each experiment writes 17 CSVs, input snapshots, provenance/settings/source hashes
in `manifest.json`, and an optional six-page PDF. Use a fresh output directory.
The PDF supports two chosen correlation methods; CSV evaluation accepts more.
The correlation oracle uses the archived target. The full-covariance oracle and
covariance diagnostic use a supplied API covariance dictionary, or otherwise
subsequent daily-close covariance. These targets can differ for intraday runs.

The core rules remain fixed: annual-refit expanding correlation-only ERP,
SPY weight clipped to [0,1] from premium/(3 x monthly variance), common trailing
252-return volatility estimates, first-next-close trading, 5 bps per dollar
bought/sold, and long-only fully invested GMV with a 25% stock cap. All portfolios
report net excess Sharpe; Parts 1/2 have no standalone portfolio Sharpe.

Missing origin pairs or held-stock returns stop the run. Full PIT corporate-action
settlement and full-history 500-stock memory/runtime remain pending. Upstream
feature/target row exclusions must be audited; filling omitted forecasts from
future observations would invalidate a portfolio comparison.

Rebuild the specification PDF:

```sh
python -m saf.evaluation.specification --output artifacts/evaluation_spec.pdf
```

## Shared run containing summary CSVs only

See [the shared-run handoff](shared_run_handoff.md). The actual run's
`monthly_loss.csv` and `oos.csv` can be imported for native matrix-loss accuracy
with `analysis/read_corrlib_summary.py`. They cannot supply pair forecasts or
portfolio weights. The separate `analysis/export_evaluation_forecasts.py` helper
extracts a small native forecast archive from stored producer-owned window
results without training, in the matching model-code environment.
