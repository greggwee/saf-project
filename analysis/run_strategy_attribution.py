"""Attribute saved daily strategy returns to monthly factors; never fit a signal."""

import argparse
from pathlib import Path

import pandas as pd

from saf.evaluation.strategy_attribution import factor_attribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument(
        "--factors", type=Path, required=True, help="Monthly native FF factors, decimals"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hac-lags", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new attribution output to preserve the audit trail.")
    factors = (
        pd.read_csv(args.factors)
        if args.factors.suffix == ".csv"
        else pd.read_parquet(args.factors)
    )
    results = factor_attribution(pd.read_csv(args.daily), factors, args.hac_lags)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.loc[results.kind == "active"].to_string(index=False))


if __name__ == "__main__":
    main()
