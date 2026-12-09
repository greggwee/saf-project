"""Run fixed robust allocations; all results are explicitly exploratory."""

import argparse
from pathlib import Path

from saf.evaluation.robust_study import run_robust_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--crsp-dir", type=Path, required=True)
    parser.add_argument("--ff-monthly", type=Path, required=True)
    parser.add_argument("--stock-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pdf", type=Path, help="Optional exploratory report from the saved results"
    )
    args = parser.parse_args()
    pdf = args.pdf
    del args.pdf
    tables = run_robust_study(**vars(args))
    selected = tables["summary"].loc[
        (tables["summary"].case == "20stocks_ewma94")
        & (tables["summary"].cost_bps == 5)
        & tables["summary"].split.isin(
            ["exposed_2023_2025", "historical_2026", "continuous_2017_2026"]
        )
    ]
    print(selected.to_string(index=False))
    if pdf:
        from saf.evaluation.robust_report import export_robust_report

        export_robust_report(args.output_dir, pdf)
        print(f"Exploratory report: {pdf.resolve()}")


if __name__ == "__main__":
    main()
