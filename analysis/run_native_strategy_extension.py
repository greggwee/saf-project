"""Run the frozen native CRSP source check and Jan-Jun2026 strategy extension."""

import argparse
from pathlib import Path

from saf.evaluation.native_strategy import run_native_extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--crsp-dir", type=Path, required=True)
    parser.add_argument("--ff-monthly", type=Path, required=True)
    parser.add_argument(
        "--stock-map", type=Path, required=True, help="CSV ticker,permno from primary study"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    tables = run_native_extension(**vars(args))
    primary = tables["summary"].loc[
        (tables["summary"].case == "20stocks_63days") & (tables["summary"].cost_bps == 5)
    ]
    print(primary.to_string(index=False))
    print(f"Native results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
