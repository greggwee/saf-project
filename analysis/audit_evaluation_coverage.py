"""Audit native prediction/PIT/return coverage without filling data or trading.

Input: native prediction chunks, annual CRSP DSF files, independent CRSP index
calendar and repository identifier/membership segments. Output: a fresh JSON
with origin-level missing pairs, historical-return gaps, PIT differences and
optional capitalization checks. No realized targets or strategy returns are read.
"""

import argparse
import json
from pathlib import Path

from saf.evaluation.native_audit import audit_native_archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--crsp-dir", type=Path, required=True)
    parser.add_argument(
        "--reference-ids",
        type=Path,
        default=Path("data/universe/sp500_pit_identifiers_segments.csv"),
    )
    parser.add_argument("--start-target", default="2015-01")
    parser.add_argument("--end-target", default="2022-12")
    parser.add_argument("--lookback", type=int, default=63)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out
    del args.out
    if output.exists():
        raise FileExistsError("Use a fresh audit JSON path; previous audits are not overwritten.")
    report = audit_native_archives(**vars(args))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Audit: {output.resolve()}")


if __name__ == "__main__":
    main()
