"""Add transparent robustness checks and a matched-frequency diagnostic benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from saf.evaluation.corrlib import prediction_files
from saf.evaluation.research_audit_study import run_research_audit
from saf.evaluation.universe_data import read_native_universe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "predictions",
        "crsp-dir",
        "ff-monthly",
        "original-dir",
        "strategies-dir",
        "out",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument(
        "--producer-loss-dir",
        type=Path,
        help="Optional producer monthly_loss.csv/oos.csv folder; aggregate-only diagnostics.",
    )
    args = parser.parse_args()
    last = pd.read_parquet(
        prediction_files(args.predictions)[-1], columns=["target_month"]
    )
    end = pd.Period(last.target_month.max(), freq="M").end_time.date().isoformat()
    print("Reading native sources and reconciling primary studies...", flush=True)
    native = read_native_universe(args.crsp_dir, args.ff_monthly, end=end)
    run_research_audit(
        args.predictions,
        native,
        args.original_dir,
        args.strategies_dir,
        args.out,
        producer_loss_dir=args.producer_loss_dir,
        progress=lambda message: print(message, flush=True),
    )
    if args.pdf:
        from saf.evaluation.research_audit_report import build_research_audit_report

        build_research_audit_report(args.out, args.pdf)
    print(f"Saved the complete research audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
