"""Compare three fixed portfolio rules across the full monthly forecast universe."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from saf.evaluation.corrlib import prediction_files
from saf.evaluation.universe_data import read_native_universe
from saf.evaluation.universe_strategy_study import (
    UniverseStrategyConfig,
    run_universe_strategy_study,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--crsp-dir", type=Path, required=True)
    parser.add_argument("--ff-monthly", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--first-test-year", type=int, default=2020)
    args = parser.parse_args()
    last = pd.read_parquet(
        prediction_files(args.predictions)[-1], columns=["target_month"]
    )
    end = pd.Period(last.target_month.max(), freq="M").end_time.date().isoformat()
    print("Reading native sources for all forecast-universe stocks...", flush=True)
    native = read_native_universe(args.crsp_dir, args.ff_monthly, end=end)
    run_universe_strategy_study(
        args.predictions,
        native,
        args.out,
        UniverseStrategyConfig(first_test_year=args.first_test_year),
        reference_dir=args.reference_dir,
        progress=lambda message: print(message, flush=True),
    )
    if args.pdf:
        from saf.evaluation.universe_strategy_report import (
            build_universe_strategy_report,
        )

        build_universe_strategy_report(args.out, args.pdf)
    print(f"Saved all strategy results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
