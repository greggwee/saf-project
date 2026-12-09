"""Run the frozen20/8-stock correlation-strategy study, without training corrlib."""

import argparse
from pathlib import Path

from saf.evaluation.strategy_study import run_strategy_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--stock-prices", type=Path, required=True)
    parser.add_argument("--spy-prices", type=Path, required=True)
    parser.add_argument("--market-returns", type=Path, required=True)
    parser.add_argument(
        "--reference-ids",
        type=Path,
        default=Path("data/universe/sp500_pit_identifiers_segments.csv"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    pdf = args.pdf
    del args.pdf
    tables = run_strategy_study(**vars(args))
    primary = tables["summary"].loc[
        (tables["summary"].case == "20stocks_63days")
        & (tables["summary"].split == "test")
        & (tables["summary"].cost_bps == 5)
    ]
    print(primary.to_string(index=False))
    if pdf:
        from saf.evaluation.strategy_report import export_strategy_report

        export_strategy_report(args.output_dir, pdf)
        print(f"Report: {pdf.resolve()}")


if __name__ == "__main__":
    main()
