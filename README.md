# Testing stage

This branch adds four evaluations around the team's correlation forecasts:
forecast accuracy, equity-premium forecasting, market/cash trading, and long-only
minimum-variance portfolios with hindsight benchmarks.

- [Combined specification PDF](docs/evaluation_handoff.pdf)
- [Editable specification](docs/evaluation_handoff.md)
- [Input/output contracts](docs/evaluation_interface.json)
- [Assumptions and required review](docs/evaluation_assumptions.json)
- [Run instructions and real-data integration](docs/evaluation.md)
- [Validation results and known limitations](docs/evaluation_validation.md)

Each specification section explains the high-level process, inputs, outputs,
detailed calculations, assumptions, and remaining work for the full S&P 500.
The current implementation is tested with synthetic data and the upstream file
formats. Actual S&P 500 validation, point-in-time membership/settlement handling,
and full-history memory/runtime work remain pending.

## Run the testing-stage demonstration

```sh
python -m pip install -e '.[dev,reports]'
python -m saf.evaluation.cli \
  --output-dir artifacts/testing_stage_demo \
  --pdf artifacts/testing_stage_demo/report.pdf
```

Use an empty output directory for each experiment. The demo uses 20 simulated
stocks and a synthetic market proxy; its smoothed forecast is a stand-in for the
team's new method. Real data require `--team-run` and adjusted SPY prices as
specified in the integration guide. Portfolio summaries include net Sharpe,
volatility, drawdown, returns and turnover; forecast-only sections do not have a
standalone portfolio Sharpe.

Rebuild the specification PDF from its editable source:

```sh
python -m saf.evaluation.specification --output docs/evaluation_handoff.pdf
```

## Upstream correlation forecasting pipeline

This package replicates **Bollerslev, Li & Tang (2026), *Forecasting and Managing Correlation
Risks*, Management Science**. It also extends the paper from the 15-minute sampling grid to
finer intraday data, using the two noise-robust estimators the paper points to:

* **Aït-Sahalia, Fan & Xiu (2010)** — quasi-MLE with refresh-time synchronisation and
  polarisation.
* **Bollerslev, Meddahi & Nyawa (2019)** — a factor-based estimator built from pre-averaging
  and a realized kernel, which also handles noise with a factor structure.

The data is cleaned by a separate workstream. This repo **ingests** it through a validated
data contract and runs the full methodology.

```
intraday prices ─┐
daily panel ─────┼─► [1] daily RCov / RCov⁻  ─► [2] 25 features + target ─► [3] rolling OLS/LASSO
monthly panel ───┘     (pluggable estimator)       (pair × month panel)        (train/val/test)
market data ─────────────────────────────────────────────────────────────────► [4] R²_OOS, DM
                                                                               [5] pairs trading, equity
                                                                                   premium, risk targeting, GMV
```

## Quick start

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q                                            # ~40 s, includes an end-to-end run
```

Run the whole pipeline on synthetic data before the real data arrives:

```bash
corrforecast synthetic data/synthetic --n-assets 40 --end 2009-12-31
corrforecast run configs/synthetic_demo.yaml
ls artifacts/synthetic_demo/results/
```

### With the team's data (`data/`, see `data/README.md`)

Once the data scripts have filled `data/crsp`, `data/compustat`, `data/ff` and
`data/taq/wrds_15min/with_overnight`, build the pipeline inputs and run:

```bash
corrforecast prepare-saf                              # -> data/processed/{daily,monthly,market}.parquet
corrforecast validate configs/saf_wrds_15min.yaml
corrforecast run configs/saf_wrds_15min.yaml          # balanced panel, 2008-2026, test 2015-2026
corrforecast run configs/saf_wrds_15min_pit.yaml      # point-in-time S&P 500 (unbalanced)
```

The intraday grid files are read in place (`data.intraday_columns` maps `permno`,
`grid_time`, `mid`). `prepare-saf` applies daily S&P 500 membership from the segments file and
adjusts the TAQ overnight return for dividends (NaN on split days). It also computes `beta`,
`size`, `bm`, `rev` and `mom` from CRSP/Compustat/FF. The other anomalies can be merged with
`--characteristics file.parquet`. The denoised variants (`saf_wrds_1min_{qmle,bmn}.yaml`) need
the 1-minute grid from `data/scripts/data_getter.py --freq 1min`.

### With inputs in the generic contract format

Put the files where `configs/baseline_15min.yaml` expects them, or edit the `data:` block,
and run:

```bash
corrforecast validate configs/baseline_15min.yaml   # data contract check
corrforecast run configs/baseline_15min.yaml        # stages: realized features forecast evaluate apps
corrforecast run configs/baseline_15min.yaml --stages forecast evaluate   # re-run later stages only
```

## Configs

| config | purpose |
|---|---|
| `baseline_15min.yaml` | the paper: 15-min midquotes plus overnight, 25 features, HAR/SHAR/SHAR-F/SHAR-F-Exp/LASSO |
| `robustness_ml.yaml` | Table 8: Ridge, ENet, PCR, FNN |
| `naive_1min.yaml` | plain 1-min RCov (shows why naive fine sampling fails) |
| `denoised_qmle_tick.yaml`, `denoised_qmle_1min.yaml` | AFX (2010) QMLE on tick data or 1-min bars |
| `denoised_bmn_tick.yaml`, `denoised_bmn_1min.yaml` | BMN (2019) on tick data or 1-min bars |
| `saf_wrds_15min.yaml`, `saf_wrds_15min_pit.yaml` | the paper on the team's TAQ 15-min grid (balanced / point-in-time) |
| `saf_wrds_1min_qmle.yaml`, `saf_wrds_1min_bmn.yaml` | denoised variants on the team's 1-min TAQ grid |
| `saf_databento_15min.yaml` | the Databento alternative source |
| `synthetic_demo.yaml` | runs everything on simulated data |

A variant config uses `extends: baseline_15min.yaml` and states only what differs. Each run
writes its resolved config, git revision and stage timings to `artifacts/<name>/`.

Compare variants on a **common target**. The target RC changes with the estimator, so R²s
scored against each run's own target are not comparable:

```bash
corrforecast compare baseline_15min denoised_bmn_tick --target-run baseline_15min
```

## Layout

```
saf/                      team shared library: universe, WRDS pulls and checks (data workstream)
data/scripts/             data pulls (WRDS TAQ / CRSP / Compustat / FF, Databento)
src/corrforecast/
  config.py               typed (pydantic) run configuration, YAML with `extends`
  data/                   schemas (data contract), loaders, synthetic data
    adapters/saf_pull.py  team data/ pulls (saf, data/scripts) -> pipeline inputs
  realized/               sampling (previous tick, refresh time), daily matrix store
    estimators/           realized_cov (BLT) | qmle_afx | bmn_factor | mrc | realized_kernel
  features/               25 BLT features, pair-month panel
  models/                 OLS / LASSO / Ridge / ENet / PCR / FNN; rolling scheme
  evaluation/             R²_OOS (EW/VW), modified Diebold–Mariano, cross-run comparison
  applications/           pairs trading, equity premium, risk targeting, GMV
  pipeline/               stage orchestration and CLI
docs/
  data_contract.md        what the data team delivers (read this first)
  methodology.md          paper equation → code map; choices where the paper is silent
  denoising_spec.md       denoising step: inputs/outputs, QMLE and BMN, granularity rules (source of truth)
```

## Development

```bash
ruff check src && ruff format --check src && mypy src && pytest -q
```

CI (`.github/workflows/ci.yml`) runs the same checks. Data and artifacts are git-ignored, so
never commit them.
