"""Export a small native forecast handoff from the producer's saved windows.

Run on the machine and matching model-code branch that produced those windows.
This reads trusted local pickles one at a time; it never retrains the models.
"""

import argparse
from pathlib import Path

from saf.evaluation.handoff import export_saved_forecasts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path("data/model_inputs"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=int, nargs="+", required=True)
    p.add_argument("--models", nargs="+", default=["corrlib", "HAR"])
    args = p.parse_args()
    info = export_saved_forecasts(args.inputs, args.run, args.out, args.assets, args.models)
    print(
        f"Exported {info['n_pair_month_rows']:,} pair/month rows, {info['target_start']} to {info['target_end']}; training performed: False"
    )


if __name__ == "__main__":
    main()
