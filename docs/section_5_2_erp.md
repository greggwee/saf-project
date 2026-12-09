# Section 5.2: Equity-premium prediction

This adds a report insert and reproducible ERP regressions for HAR, BLT lasso
and Leg 2 without regimes. Each model supplies an equal-weighted and a
value-weighted average-correlation predictor. The application evaluates Leg 2
without regimes, separately from the window-selected model in the forecasting
results.

## Insert into the report

After subsection 5.1, include the section from a main document in `paper/`:

```latex
\input{sections/section_5_2_erp.tex}
```

The parent preamble needs `amsmath` and `booktabs`. The insert inherits the
parent document's font, numbering and table references. The standalone
`paper/section_5_2_preview.tex` displays subsection 5.2 and Table 4, assuming
Table 3 belongs to the preceding risk-management application. Its counters
are preview-only; they do not belong in the main report.

## Reproduce all three models

Use the repository's existing Python environment (numpy and pandas). The
following four CSV inputs stay outside Git, following repository data rules:

- `premium_dataset.csv` and `premium_scores.csv`, from
  `artifacts/final_three_models_2026_12_08_v1/`.
- `erp_pairwise_inference.csv` and `erp_mean_benchmark_inference.csv`, from
  `artifacts/final_three_models_erp_inference_2026_12_08_v1/`.

Put them together in `data/evaluation/erp/` (ignored by Git), then run:

```sh
make section-5-2-erp PY=python3
```

For a different input directory:

```sh
python3 analysis/run_section_5_2_erp.py --inputs-dir /path/to/erp-inputs
```

The runner calls the shared `saf.evaluation.premium` functions. It expands the
regression estimation sample from 60 months, refits coefficients annually,
updates the historical-mean benchmark monthly, and reproduces 468 test
predictions (78 months for each of six predictors). It checks every table score
against the saved audit and checks that fits use no unavailable outcomes.
Recomputed predictions and scores go to `tmp/recomputed/`.

The document builder verifies the six reported R-squared values against the
stored mean squared prediction errors and checks the six uncertainty intervals
used in the prose. It uses the existing 12-month block-bootstrap inference;
it does not rerun that inference or retrain the upstream correlation models.
Input hashes are written to `validation.json`.

To regenerate the LaTeX without a compiler:

```sh
make section-5-2-erp-source PY=python3
```

The standard build uses Tectonic and writes `section_5_2_erp.pdf`. A local cached
bundle can be supplied through `--bundle PATH` to either Python script. The
preview can also be compiled directly with an existing LaTeX installation.
Generated PDFs, temporary files and validation receipts are build outputs;
only Python, LaTeX and documentation sources are committed on this branch.

## Finding

Leg 2 performs similarly to pooled lasso. The exploratory paired forecast-loss
intervals include zero relative to HAR, lasso and the prevailing mean. The
section therefore reports limited incremental ERP benefit from local modelling,
conditional on the supplied stock coverage.
