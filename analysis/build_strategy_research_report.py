"""Render the strategy study and native supplement as a bookmarked PDF."""

import argparse
from pathlib import Path

from saf.evaluation.strategy_reporting import export_complete_strategy_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-study", type=Path, required=True)
    parser.add_argument("--native-study", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_complete_strategy_report(args.primary_study, args.native_study, args.audit, args.output)
    print(f"Research report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
