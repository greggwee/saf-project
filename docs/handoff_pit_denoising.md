# Handoff: point-in-time S&P 500 denoising runs (15-minute)

For: Greg's coding agent. Written 2026-12-02. This file: `docs/handoff_pit_denoising.md`. Repo `greggwee/saf-project`, branch
`feature/denoising-pit` (configs in commit `6bda9f4`, on top of `feature/denoising-pipeline` at `0eaa476`).

## Why

The denoising runs on Drive (`denoised/wrds_15min_rcov|bmn|qmle`) use the **244-stock balanced
panel** (`universe_rule: balanced`, `balanced_min_coverage: 0.99`). That count is set by index
turnover, not data quality: of 897 PERMNOs that were S&P 500 members at some point in
2008-01-02..2026-06-30, only 244 were members on at least 99% of the days.

The project uses the **point-in-time (PIT) S&P 500**: the feature panel takes the members at each
month end (`saf.links.members_at`), about 500 stocks a month. The denoised matrices must cover
the same universe, so the raw and denoised legs give features for the same pairs. Nothing is
restricted to the 244 stocks any more.

Scope agreed with the team:
- **15-minute grid only** (no 1-minute grid exists).
- **Two runs:** `realized_cov` (BLT baseline) and `bmn_factor`. QMLE is not rerun (kept only as
  the existing check on the 244 panel).
- Same input, overnight returns, sample and estimator parameters as the current runs; the only
  change is `universe_rule: all`.

## What to run

### 1. Code

```bash
git fetch origin
git checkout feature/denoising-pit
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

The new configs are `configs/denoising/wrds_15min_rcov_pit.yaml` and
`configs/denoising/wrds_15min_bmn_pit.yaml`. Each `extends` the existing 15-minute config and sets
only `name` and `data.universe_rule: all`. Do not edit the estimator parameters.

### 2. Input data

The WRDS TAQ 15-minute grid with adjusted overnight returns, team Drive folder `wrds_15min`
(https://drive.google.com/drive/folders/1d30PVxW9MHoVTViilh_mB-TI0IxXEusa), subfolder
`adjusted/`: one `YYYY-MM.parquet` per month, 2008-01..2026-06, about 2 GB in all. It is the
same input as the existing runs. If it is already at `data/taq/wrds_15min/adjusted/`, skip this.
Otherwise download `adjusted/` there (`data/` is gitignored; never commit data, WRDS licence).

Nothing else is needed: calendar, universe and `ret_overnight_adj` come from these files.

### 3. Validate

```bash
corrforecast validate configs/denoising/wrds_15min_rcov_pit.yaml
```

Expect 4,651 trading days and **about 900 assets** (not 244). If it reports 244, the config is
not the PIT one.

### 4. Run (rcov first: faster, and it has an exact check)

```bash
corrforecast denoise configs/denoising/wrds_15min_rcov_pit.yaml --n-jobs 4
corrforecast denoise configs/denoising/wrds_15min_bmn_pit.yaml --n-jobs 4
```

Outputs: `artifacts/wrds_15min_rcov_pit/daily/` and `artifacts/wrds_15min_bmn_pit/daily/`
(`assets.npy`, `dates/`, `cov/`, `semicov/`, `diagnostics/`, `meta.json`; spec §2.2). The
existing `wrds_15min_rcov` / `wrds_15min_bmn` artifacts are not touched (different run names).

Resources (estimates for N ~ 900):
- **Disk:** 4,651 days x 900 x 900 x 4 bytes ~ 15 GB per matrix kind, so **~30 GB per run**
  (cov + semicov), ~60 GB for both. Check free space first.
- **Memory:** the denoiser stacks one year before writing: ~5-7 GB peak. Lower `--n-jobs` if
  memory is tight.
- **Resume:** years already written are skipped, so an interrupted run restarts where it stopped.
  `--overwrite` recomputes them.

## Checks before reporting back

Run these after the runs finish and report the printed numbers.

```python
import numpy as np
import pandas as pd
from corrforecast.realized.store import DailyMatrixStore

pit = DailyMatrixStore("artifacts/wrds_15min_rcov_pit/daily")
bal = DailyMatrixStore("artifacts/wrds_15min_rcov/daily")      # existing 244-stock run

# 1. Universe and calendar
print("assets", len(pit.assets), "days", len(pit.dates()))          # ~900, 4651

# 2. Stocks with data per day: about 500 (members of that month), never ~900
for y in (2008, 2016, 2025):
    _, c = pit.load("cov", start=pd.Timestamp(f"{y}-01-01"), end=pd.Timestamp(f"{y}-12-31"),
                    dtype=np.float32)
    n = np.isfinite(np.diagonal(c, axis1=1, axis2=2)).sum(1)
    print(y, "stocks per day: min", n.min(), "median", int(np.median(n)), "max", n.max())

# 3. Exact check: realized_cov is pairwise, so on the 244 balanced stocks the PIT run must
#    equal the existing balanced run (verified to be exactly 0 on synthetic data).
idx = np.searchsorted(pit.assets, bal.assets)
assert np.array_equal(pit.assets[idx], bal.assets)
for k in ("cov", "semicov"):
    for y in pit.years():
        s, e = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        _, a = pit.load(k, start=s, end=e, dtype=np.float32)
        _, b = bal.load(k, start=s, end=e, dtype=np.float32)
        a = a[:, idx][:, :, idx]
        print(k, y, "max abs diff", np.nanmax(np.abs(a - b)),
              "same NaN pattern", np.array_equal(np.isnan(a), np.isnan(b)))
```

Expected: check 3 gives max abs diff 0 (or float32 rounding) and the same NaN pattern every
year. Anything else is a bug: stop and report it before running BMN.

For BMN there is no exact check: its factors are estimated on the wider cross-section, so its
values on the 244 stocks will differ from `wrds_15min_bmn`. Report instead, from
`diagnostics/<year>.parquet`: the median and 90th percentile of `n_factors` per year, the share
of stock-days with `psd == False`, and any year that failed.

## What to report back

1. The commit you ran (`git rev-parse HEAD`; should be `6bda9f4` or later on this branch).
2. The numbers from the checks above, and the wall-clock time of each run.
3. Where the two `artifacts/<run>/daily/` folders are. **Do not upload them to Drive** (~30 GB
   each): the feature build (`data/scripts/build_features.py --daily-store
   artifacts/<run>/daily` on branch `feature/denoised-features`) can run on the machine that
   holds them.

## Known issues, not blockers

- **AZO (PERMNO 76605):** quotes missing on more than half the grid on about 105 days,
  2024-06..2025-10. The pull only leaves a grid point empty before the day's first valid NBBO
  (`best_bid > 0 AND best_ask >= best_bid`), so AZO's first valid quote comes after midday on
  those days. Over the same period `n_crsp_fallback` in the coverage files rises to every stock
  (CRSP ticker matching instead of the WRDS link). Not caused by our code; being checked on the
  pull side. Run as is.
- One of the 4,652 NYSE sessions in the sample is absent from the TAQ pull (4,651 days).
- In a fresh environment with a newer pandas, `tests/test_wrds_pull.py::test_date_sentinel_becomes_nat`
  fails: a pandas-version issue in the WRDS pull tests, unrelated to denoising.

## Do not

- Change estimator parameters, the sample, or `docs/denoising_spec.md` for these runs.
- Commit anything under `data/` or `artifacts/`.
- Rerun QMLE or start 1-minute runs.
