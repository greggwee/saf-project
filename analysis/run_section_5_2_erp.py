"""Reproduce Section 5.2 ERP regressions for all three correlation models.

Run from the repository environment with numpy and pandas installed. The input
contains the already-generated EW/VW forecast correlations, not stock-pair model
training data. Regression logic is imported from the project's shared library.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--inputs-dir", type=Path, help="Directory containing the ERP CSV inputs")
    parser.add_argument("--bundle", type=Path, help="Optional local Tectonic bundle")
    parser.add_argument("--source-only", action="store_true", help="Skip PDF compilation")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))

    import numpy as np
    import pandas as pd
    from saf.evaluation.premium import expanding_window_predictions, score_predictions

    inputs = args.inputs_dir.resolve() if args.inputs_dir else root / "data/evaluation/erp"
    dataset = pd.read_csv(inputs / "premium_dataset.csv")
    predictors = [f"{model}_{weight}" for model in ("HAR", "blt_lasso", "leg2_no_regime")
                  for weight in ("ew", "vw")]
    predictions = expanding_window_predictions(
        dataset, first_test_year=2020, min_train_months=60, predictor_columns=predictors,
    )
    scores = score_predictions(predictions).set_index("predictor").sort_index()
    reference = pd.read_csv(inputs / "premium_scores.csv").set_index("predictor").sort_index()
    if list(scores.index) != list(reference.index):
        raise ValueError("Predictor set differs from the audited evaluation")
    if set(scores.n_months) != {78}:
        raise ValueError("Expected 78 test months per predictor")
    columns = ["mse", "historical_mean_mse", "oos_r2"]
    if not np.allclose(scores[columns], reference[columns], atol=1e-12, rtol=1e-10):
        raise ValueError("Recomputed regression scores differ from the audited evaluation")
    if predictions.target_month.min() != pd.Period("2020-01", freq="M") or \
            predictions.target_month.max() != pd.Period("2026-06", freq="M"):
        raise ValueError("Unexpected target dates")
    if not (predictions.fit_through_month <= predictions.asof_month).all():
        raise ValueError("A fitted regression uses an unavailable outcome")

    output = root / "tmp/recomputed"
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "premium_predictions.csv", index=False)
    scores.reset_index().to_csv(output / "premium_scores.csv", index=False)
    (output / "regression_check.json").write_text(json.dumps({
        "status": "passed", "models": ["HAR", "blt_lasso", "leg2_no_regime"],
        "weightings": ["ew", "vw"], "test_months_per_predictor": 78,
        "prediction_rows": len(predictions), "reproduces_saved_scores": True,
        "no_future_outcomes_in_regression_fits": True,
        "inference": "Uses previously audited block-bootstrap intervals; not re-estimated here",
    }, indent=2) + "\n", encoding="utf-8")

    command = [sys.executable, str(root / "analysis/build_section_5_2_erp.py"), "--root", str(root)]
    command.extend(["--inputs-dir", str(inputs)])
    if args.bundle:
        command.extend(["--bundle", str(args.bundle.resolve())])
    if args.source_only:
        command.append("--source-only")
    subprocess.run(command, check=True)
    print(f"Reproduced {len(predictions)} ERP predictions and all six table scores.")


if __name__ == "__main__":
    main()
