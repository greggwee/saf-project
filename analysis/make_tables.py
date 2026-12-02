"""Write the paper / slides tables from the model results (run_corrlib.py evaluate).

Input: results/corrlib_15min/{oos,selection}.csv. Output: paper/tables/*.tex (slides reuse them).

    python analysis/make_tables.py
    python analysis/make_tables.py --results results/corrlib_15min --out paper/tables
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from saf.report import latex_table, oos_table, subperiod_table  # noqa: E402

SOURCE = "analysis/make_tables.py"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--results", default=str(ROOT / "results" / "corrlib_15min"))
    a.add_argument("--out", default=str(ROOT / "paper" / "tables"))
    args = a.parse_args()
    res, out = Path(args.results), Path(args.out)
    if not (res / "oos.csv").exists():
        sys.exit(f"no {res / 'oos.csv'}: run `make model` (or the Modal stages) first")
    out.mkdir(parents=True, exist_ok=True)
    oos = pd.read_csv(res / "oos.csv")
    (out / "oos.tex").write_text(latex_table(
        oos_table(oos), [("model", "Model", None), ("R2_EW_pct", "R2 EW (%)", "{:.2f}"),
                         ("R2_VW_pct", "R2 VW (%)", "{:.2f}"), ("DM_stat", "DM", "{:.2f}"),
                         ("DM_p", "p", "{:.3f}"), ("BLT_DM_EW", "DM (BLT)", "{:.2f}"), ("T", "T", "{:.0f}")],
        SOURCE))
    (out / "oos_subperiods.tex").write_text(latex_table(
        subperiod_table(oos), [("model", "Model", None), ("period", "Period", None),
                               ("R2_EW_pct", "R2 EW (%)", "{:.2f}"), ("R2_VW_pct", "R2 VW (%)", "{:.2f}")],
        SOURCE))
    if (res / "selection.csv").exists():
        sel = pd.read_csv(res / "selection.csv")
        (out / "selection.tex").write_text(latex_table(
            sel, [("window", "Window", "{:.0f}"), ("test", "Test months", None), ("selected", "Selected", None),
                  ("val_R2", "Val. R2", "{:.4f}")], SOURCE))
    print(f"tables written to {out}")


if __name__ == "__main__":
    main()
