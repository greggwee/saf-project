# SAF project: correlation forecasting with denoised realized covariances

Team project for Statistical Aspects of Finance. It replicates and extends Bollerslev, Li & Tang
(2026), *Forecasting and Managing Correlation Risks* (BLT; `Bollerslev.pdf`), on 15-minute NBBO
midquotes of the point-in-time S&P 500. Engineering rules: [repo_guidelines.md](repo_guidelines.md).

This branch holds the **denoising pipeline**: one trading day of intraday prices in, one daily
covariance matrix out, for every day of the sample. These daily matrices are the input of every
later stage (features, forecasting models, evaluation, applications). The method is specified in
[docs/denoising_spec.md](docs/denoising_spec.md), the source of truth for this code.

```
intraday prices ─► estimator (one day) ─► + overnight, ×252 ─► daily store ─► features ─► models
                   realized_cov | qmle_afx | bmn_factor          artifacts/<run>/daily/
```

| Estimator | Paper | Addresses |
|---|---|---|
| `realized_cov` | BLT eq. (1), the baseline | none (plain realized covariance) |
| `qmle_afx` | Aït-Sahalia, Fan & Xiu (2010) | microstructure noise, asynchronous quotes |
| `bmn_factor` | Bollerslev, Meddahi & Nyawa (2019) | noise, asynchronicity, few returns for many stocks |

## Setup

```bash
uv venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
pytest -q
```

## Run the denoising step on the team's data

The WRDS TAQ 15-minute grid goes in `data/taq/wrds_15min/adjusted/YYYY-MM.parquet`
(`data/scripts/data_getter.py`, then `data/scripts/adjust_overnight.py`, see
[data/README.md](data/README.md)). Nothing else is needed: the calendar, the universe and the
overnight returns (`ret_overnight_adj`, adjusted for splits and dividends) are read from the
same files. With only `with_overnight/`, override `data.intraday` and set
`data.overnight_column: ret_overnight_raw` (spec §1.2).

```bash
corrforecast validate configs/denoising/wrds_15min_bmn.yaml    # 244 stocks, 4651 days
corrforecast denoise configs/denoising/wrds_15min_rcov.yaml    # BLT baseline
corrforecast denoise configs/denoising/wrds_15min_bmn.yaml --n-jobs 4
corrforecast denoise configs/denoising/wrds_15min_qmle.yaml --n-jobs 4
corrforecast denoise configs/denoising/wrds_15min_rcov_pit.yaml --n-jobs 4  # point-in-time S&P 500
corrforecast denoise configs/denoising/wrds_15min_bmn_pit.yaml --n-jobs 4
```

Each run writes `artifacts/<name>/daily/` (spec §2.2): `assets.npy`, `dates/<year>.npy`,
`cov/<year>.npy` and `semicov/<year>.npy` (float32 `[days, N, N]`, annualised, overnight
included), `diagnostics/<year>.parquet` and `meta.json`. Years already written are skipped, so
an interrupted run resumes; `--overwrite` recomputes them. Reading a run:

```python
from corrforecast.realized.psd import cov_to_corr
from corrforecast.realized.store import DailyMatrixStore

store = DailyMatrixStore("artifacts/wrds_15min_bmn/daily")
dates, cov = store.load("cov")          # (n_days, N, N); rows/columns follow store.assets (PERMNO)
corr = cov_to_corr(cov)                 # daily correlation matrices
diag = store.load_diagnostics([2020])   # per (date, asset_id): n_returns, n_factors, ...
```

On the 15-minute grid (26 returns a day) QMLE is a check that should match RCov, not an
improvement, and BMN acts as a factor-structured RCov (spec §4–5). The noise corrections pay
off on finer input: `wrds_1min_qmle.yaml` and `wrds_1min_bmn.yaml` read the 1-minute grid from
`data_getter.py --freq 1min`.

With CRSP pulled (`data/scripts/pull_wrds.py`), `corrforecast prepare-saf` builds
`data/processed/daily.parquet`; set `data.daily` to it for dividend-adjusted overnight returns
and daily index membership (spec §1.2).

## Configs (`configs/denoising/`)

| config | purpose |
|---|---|
| `wrds_15min_rcov.yaml` | BLT baseline on the team's TAQ grid, balanced panel 2008–2026 |
| `wrds_15min_qmle.yaml`, `wrds_15min_bmn.yaml` | QMLE and BMN on the same grid |
| `wrds_15min_rcov_pit.yaml`, `wrds_15min_bmn_pit.yaml` | baseline and BMN on the point-in-time S&P 500 (every member, N ~ 900 over 2008–2026, ~30 GB per run): the universe of the feature panel |
| `wrds_1min_qmle.yaml`, `wrds_1min_bmn.yaml` | QMLE and BMN on the 1-minute grid |
| `databento_15min_rcov.yaml` | baseline on the Databento alternative source |
| `blt_15min.yaml` | baseline on the generic data contract ([docs/data_contract.md](docs/data_contract.md)) |
| `naive_1min.yaml`, `qmle_tick.yaml`, `bmn_tick.yaml`, `qmle_1min.yaml`, `bmn_1min.yaml` | variants on the generic contract (tick quotes, 1-min bars) |
| `synthetic.yaml` | simulated data: `corrforecast synthetic data/synthetic` first |

A config may start with `extends: other.yaml` and state only what differs.

## Layout

```
saf/                      team shared library: universe, WRDS pulls and checks
data/                     data pulls by source, see data/README.md (pulled data is gitignored)
src/corrforecast/
  config.py               DenoiseConfig: data + realized sections of a run (YAML with `extends`)
  data/                   data contract (schemas), loaders, saf_pull adapter, synthetic data
  realized/               sampling, estimators/, compute.py (the step), store.py (daily store)
  pipeline/cli.py         corrforecast denoise | validate | prepare-saf | synthetic
configs/denoising/        run configs
docs/                     denoising_spec.md (source of truth), data_contract.md
tests/                    pytest, synthetic data only
```

## Development

```bash
ruff check src && ruff format --check src && mypy src && pytest -q
```
