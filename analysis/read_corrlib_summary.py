"""Read real corrlib summary files and report which evaluation inputs are missing."""

import argparse
from pathlib import Path

from saf.evaluation.summary import export_summary_report, import_run_summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-url")
    args = p.parse_args()
    result = import_run_summary(args.run, args.out, args.source_url)
    export_summary_report(result, args.out / "shared_run_accuracy.pdf")
    print(result["accuracy"].to_string(index=False))
    print(
        "Parts 2-4 require pair-level forecasts; no portfolio performance computed from summaries."
    )


if __name__ == "__main__":
    main()
