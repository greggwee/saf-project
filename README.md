# SAF project: regime-aware forecasting of S&P 500 correlations

Team project for Statistical Aspects of Finance (Columbia). We replicate and extend
Bollerslev, Li & Tang (Management Science 2026, `Bollerslev.pdf`): next-month realized
correlations of every pair of the point-in-time S&P 500, from 15-minute NBBO midquote returns
plus an overnight return, forecast with a regime-aware two-leg model.

How the repo is organised and how we work (branches, commits, PRs, paper as code):
[repo_guidelines.md](repo_guidelines.md).

## Pipeline

```
WRDS TAQ + CRSP/Compustat/FF ──► data/taq, data/crsp, ...        data/scripts/data_getter.py, pull_wrds.py
   15-min grid + overnight     ──► data/taq/wrds_15min/adjusted   data/scripts/adjust_overnight.py
   pair-month features         ──► data/features/                 data/scripts/build_features.py
   corrlib inputs              ──► data/model_inputs/             data/scripts/build_model_inputs.py
   model, per rolling window   ──► results/corrlib_15min/         analysis/run_corrlib.py | modal_corrlib.py
   tables                      ──► paper/tables/                  analysis/make_tables.py
   whitepaper, slides          ──► paper/final.pdf, slides/       make paper, make slides
```

Data is never committed (WRDS / Databento licences). The built `features/` folder is shared on the
team Drive, so the model stage runs without WRDS access. See [data/README.md](data/README.md) for
every dataset and how to rebuild it.

## Denoising pipeline

`src/corrforecast/` turns one day of intraday prices into one daily covariance matrix (plain
realized covariance, QMLE or BMN), configured in `configs/denoising/`. The model stage uses the
BMN port in `saf/denoise.py`, which the tests check against it. See
[docs/denoising_pipeline.md](docs/denoising_pipeline.md) and the specification
[docs/denoising_spec.md](docs/denoising_spec.md).

## Downstream evaluation stage

The `feature/testing-stage-corrlib` integration adds four evaluations of saved
corrlib forecasts: correlation accuracy, equity-premium forecasting, SPY/cash
allocation and long-only global minimum variance portfolios. See
[the run guide](docs/evaluation.md), [per-section specification](docs/evaluation_handoff.md)
and [validation record](docs/evaluation_validation.md).
For the actual eight-stock forecast comparison and remaining HAR handoff, see the
[shared forecast handoff and actual-model example](docs/shared_run_handoff.md).

`pip install -r requirements-evaluation.txt` installs the evaluation/report tools
without model-training dependencies. `python -m saf.evaluation.cli --help` shows
how to connect forecast archives and independent stock/market return files.
The exporter saves benchmarks alongside the selected model. The shared-run
example evaluates actual corrlib forecasts against explicit historical persistence.
The separate price-only example retains labelled placeholder forecasts.

Additional research evaluates maximum diversification, a common momentum signal
with a tracking-risk limit, and equal-weight volatility targeting. The
[strategy guide](docs/correlation_strategy_guide.md) specifies inputs, outputs and
commands; the [frozen protocol](docs/correlation_strategy_research.md) and
[results](docs/correlation_strategy_results.md) preserve the development search
and unfavorable comparisons. A separately frozen native-return supplement
checks source consistency and January-June 2026 without changing the strategy.

A second [robust allocation study](docs/robust_strategy_guide.md) adds effective-
holding constraints, equal-risk budgeting, equal-weight anchoring, target
smoothing, EWMA volatility and a Ledoit-Wolf correlation control. It uses one
continuous ledger and explicitly labels all reused history exploratory. The
[round-two protocol](docs/robust_strategy_protocol.md) preserves the fixed rules.

## Setup

```bash
pip install -r requirements-dev.txt     # saf (editable) + model extras + pytest, modal
make test                               # every test, synthetic data only (~2 min)
```

macOS: LightGBM needs OpenMP (`brew install libomp`). LaTeX (`latexmk`) is needed for
`make paper` / `make slides`.

## Running the model (15-min grid)

Put the Drive `features/` folder in `data/features/`, then locally:

```bash
make model-inputs        # data/features -> data/model_inputs
make model               # every window, then the evaluation (SPACE=fast by default)
make all                 # tables, paper, slides
```

or on Modal, one container per rolling window (see [analysis/README.md](analysis/README.md)):

```bash
modal volume create saf-model && modal volume put saf-model data/features /features
make modal-inputs && make modal-fit      # then `make modal-status` until every window is done
make modal-evaluate && make all
```

`make help` lists every target.

## Layout

| Folder | Contents |
| --- | --- |
| `saf/` | the shared library: universe, WRDS, grid, returns, realized measures, features, model inputs, `saf.corrlib` (model stage), `saf.risk` (simulated alpha and the risk-managed book), report tables |
| `src/corrforecast/` | the denoising pipeline (daily covariance matrices), `configs/denoising/` |
| `data/scripts/` | thin CLIs that pull and build the datasets |
| `analysis/` | thin CLIs that run the model and write the tables of the paper and slides |
| `docs/corrlib/` | model specification (`SPEC.md`), design decisions, model README |
| `docs/risk/` | risk-management specification (`SPEC.md`) and design decisions |
| `paper/`, `slides/` | LaTeX sources; tables come from `analysis/make_tables.py` |
| `tests/` | pytest on synthetic data (`tests/corrlib/` for the model, `tests/risk/` for `saf.risk`) |
| `notebooks/` | exploration only |
