"""Run all four evaluation sections on native monthly forecast-universe stocks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from saf.evaluation.corrlib import prediction_files
from saf.evaluation.universe_data import read_native_universe
from saf.evaluation.universe_suite import FullUniverseConfig, run_full_universe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--crsp-dir", type=Path, required=True)
    parser.add_argument("--ff-monthly", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-test-year", type=int, default=2020)
    parser.add_argument(
        "--end",
        help="Realized source cutoff; defaults to the final archive target month-end.",
    )
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    print(
        "Reading native daily, monthly, terminal and risk-free sources...", flush=True
    )
    end = args.end
    if end is None:
        final_chunk = pd.read_parquet(
            prediction_files(args.predictions)[-1], columns=["target_month"]
        )
        end = (
            pd.Period(final_chunk.target_month.max(), freq="M")
            .end_time.date()
            .isoformat()
        )
    native = read_native_universe(args.crsp_dir, args.ff_monthly, end=end)
    print("Running full-universe accuracy, ERP, index/cash and GMV...", flush=True)
    run_full_universe(
        args.predictions,
        native,
        args.out,
        FullUniverseConfig(first_test_year=args.first_test_year),
        progress=lambda message: print(message, flush=True),
    )
    if args.pdf:
        from saf.evaluation.universe_report import build_full_universe_report

        build_full_universe_report(args.out, args.pdf)
    print(f"Saved evaluation outputs to {args.out}", flush=True)


if __name__ == "__main__":
    main()
