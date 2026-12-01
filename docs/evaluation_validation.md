# Testing-stage validation

Checked on 2026-12-01 with Python 3.12.14, Ruff 0.17.6 and Mypy 2.4.1.
The branch is based on forecasting-pipeline commit
`70d505924f4de0ecc32664bae59f6c052a9da0fe`.

| Check | Result |
| --- | --- |
| Repository test suite | 122 passed; five existing pandas FutureWarnings in `src/corrforecast/features/build.py`. |
| Lint | Passed for `src`, `saf/evaluation` and the evaluation tests. |
| Formatting | Passed for the same files. |
| Complete synthetic evaluation | All four sections, 17 result tables, input snapshots, manifest and six-page results PDF produced. |
| Specification PDF | Rebuilt from the editable Markdown; 15 pages checked visually. |
| Synthetic 500-stock dimensions | One month of pair scoring and EW/VW aggregation, plus one constrained 500-by-500 GMV solve passed. |
| Upstream type checking | Eight existing errors in four files; reproduced unchanged on the base commit. |

The 31 tests for earlier standalone workspace prototypes also passed before this
branch was prepared. Those prototypes are not included here; their reusable logic
is consolidated in `saf/evaluation` and covered by the repository tests above.

## Repeat the checks

Install from the repository root with
`python -m pip install -e '.[dev,reports]'`, then run:

```sh
python -m pytest -q
ruff check src saf/evaluation tests/test_evaluation_*.py
ruff format --check src saf/evaluation tests/test_evaluation_*.py
mypy src
python -m saf.evaluation.cli \
  --output-dir artifacts/testing_stage_demo \
  --pdf artifacts/testing_stage_demo/report.pdf
python -m saf.evaluation.specification --output docs/evaluation_handoff.pdf
```

Use a fresh output directory for the demo. The final two commands require the
optional `reports` dependency. The saved run manifest records the actual settings
and input/source hashes.

## Existing type-check failures

`mypy src` currently reports the same eight errors on both this branch and an
isolated copy of the unmodified base commit, using the same installed dependencies:

- `saf/wrds_pull.py`: five optional-value annotation/argument errors.
- `src/corrforecast/realized/store.py`: one missing list annotation.
- `src/corrforecast/data/synthetic.py`: one NumPy save-argument type error.
- `src/corrforecast/realized/estimators/qmle.py`: one NumPy scalar-to-int type error.

These source files are unchanged by the testing-stage implementation. The current
upstream CI runs this type-check command before pytest, so it may stop there even
though the local test suite passes. No claim is made that remote CI has passed.

## Remaining validation

Real S&P 500 data and actual group forecasts have not been supplied or evaluated.
Full-history 500-stock memory/runtime, point-in-time entry/exit eligibility and
delisting/merger settlement need further implementation and validation. The
single-month dimension check is not evidence that a full-history run is ready.

Simulation verifies calculations and accounting. It does not establish forecast
superiority or achievable investment performance. See the per-section assumptions
and planned changes in [the specification](evaluation_handoff.md).
