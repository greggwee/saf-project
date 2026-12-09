"""Write the paper / slides figures from the model results (run_corrlib.py evaluate).

Input: results/corrlib_15min/{selection,families,regime_path,oos,monthly_loss,hyperparameters,trees}.csv.
Output: paper/figures/*.pdf (slides reuse them); each figure is skipped if its CSV is missing.

    python analysis/make_figures.py
    python analysis/make_figures.py --results results/corrlib_15min_v31 --out paper/figures
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from saf.figures import (cumulative_loss_figure, hyperparameter_figure, oos_figure, selection_figure,  # noqa: E402
                         tree_size_figure)


def _read(res, name, **kw):
    p = res / f"{name}.csv"
    return pd.read_csv(p, **kw) if p.exists() else None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--results", default=str(ROOT / "results" / "corrlib_15min"))
    a.add_argument("--out", default=str(ROOT / "paper" / "figures"))
    args = a.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sel, fam, rp = _read(res, "selection"), _read(res, "families"), _read(res, "regime_path")
    oos, ml = _read(res, "oos"), _read(res, "monthly_loss")
    hp = _read(res, "hyperparameters", dtype={"value": str})
    trees = _read(res, "trees")
    figs = {"selection": (sel is not None, lambda: selection_figure(sel, fam, rp)),
            "oos_r2": (oos is not None, lambda: oos_figure(oos)),
            "cumulative_loss": (ml is not None, lambda: cumulative_loss_figure(ml)),
            "hyperparameters": (hp is not None and len(hp), lambda: hyperparameter_figure(hp)),
            "tree_sizes": (trees is not None and len(trees) and "config" in trees
                           and trees["config"].str.contains("pen-splits").any(), lambda: tree_size_figure(trees))}
    for name, (ok, make) in figs.items():
        if ok:
            make().savefig(out / f"{name}.pdf")
            print(f"wrote {out / name}.pdf")
    if sel is None and oos is None:
        sys.exit(f"no result CSVs in {res}: run the model (make model or the Modal stages) first")


if __name__ == "__main__":
    main()
