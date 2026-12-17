"""Write the paper / slides tables from the model results (run_corrlib.py evaluate).

Input: results/corrlib_15min/{oos,selection,ablation,hyperparameters,regimes,monthly_loss,
coefficient_stability,breakdown,trees}.csv.
Output: paper/tables/*.tex (slides reuse them). Each table is a ``tabular`` followed by notes that
define every column and row (saf.report), so it reads on its own; the paper adds the caption.

    python analysis/make_tables.py
    python analysis/make_tables.py --results results/corrlib_15min --out paper/tables
    python analysis/make_tables.py --results results/leg2_v6 --leg1-results results/corrlib_15min_v31

--leg1-results: an earlier run that searched both legs. When the main run has no Leg 1 (the `leg2`
space), the OOS tables' notes say why Leg 1 was left out with that run's numbers (saf.report.leg1_note).
--build-log: the feature build's log; adds the share of member pairs the build left out (the paper's
coverage limitation).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from saf.report import (ABLATION_NOTES, ABLATION_SHORT_LABELS, ABLATION_SHORT_NOTES, HYPERPARAMETER_NOTES, OOS_NOTES, SELECTION_NOTES,  # noqa: E402
                        fmt_p, leg1_comparison, leg1_note, number_macros, oos_short_notes,
                        SUBPERIOD_NOTES, LW_NOTES, TREE_NOTES, ablation_table, hyperparameter_table, latex_table,
                        lw_table, model_notes, oos_table, selection_table, subperiod_table, tree_table,
                        coverage_macros, diagnostic_macros, macro_lines, subperiod_compact)

SOURCE = "analysis/make_tables.py"
R2 = r"$R^2_{\mathrm{rel}}$"


def write(path, df, columns, notes=None, align=None):
    path.write_text(latex_table(df, columns, SOURCE, notes=notes, escape_headers=False, align=align))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--results", default=str(ROOT / "results" / "corrlib_15min"))
    a.add_argument("--out", default=str(ROOT / "paper" / "tables"))
    a.add_argument("--leg1-results", help="earlier run with Leg 1 (oos.csv, selection.csv), cited in the notes")
    a.add_argument("--build-log", help="build_log.csv of the run's feature build: size of the dropped-pair gap")
    args = a.parse_args()
    res, out = Path(args.results), Path(args.out)
    if not (res / "oos.csv").exists():
        sys.exit(f"no {res / 'oos.csv'}: run `make model` (or the Modal stages) first")
    out.mkdir(parents=True, exist_ok=True)
    oos = pd.read_csv(res / "oos.csv")
    leg1 = None
    if args.leg1_results:
        l1 = Path(args.leg1_results)
        if not (l1 / "oos.csv").exists():
            sys.exit(f"no {l1 / 'oos.csv'} (--leg1-results)")
        leg1 = leg1_comparison(pd.read_csv(l1 / "oos.csv"),
                               pd.read_csv(l1 / "selection.csv") if (l1 / "selection.csv").exists() else None)
    full = oos_table(oos)
    no_leg1 = [] if {"leg1_no_regime", "hmm_leg1"} & set(full["model"]) else [leg1_note(leg1)]
    write(out / "oos.tex", full,
          [("label", "Model", None), ("R2_EW_pct", f"{R2} EW (\\%)", "{:.2f}"),
           ("R2_VW_pct", f"{R2} VW (\\%)", "{:.2f}"), ("R2_EW_LW_pct", "EW vs LW (\\%)", "{:.2f}"),
           ("R2_VW_LW_pct", "VW vs LW (\\%)", "{:.2f}"), ("DM_stat", "DM", "{:.2f}"), ("DM_p", "$p$ (HAC)", fmt_p),
           ("BLT_DM_EW", "DM (BLT)", "{:.2f}"), ("BLT_DM_EW_p", "$p$ (BLT)", fmt_p), ("T", "$T$", "{:.0f}")],
          [model_notes(full["model"])] + OOS_NOTES + no_leg1)
    short = full[~full["model"].isin(["sector_block"])].copy()      # the short paper's table
    short["label"] = short["label"].replace({"Selected per window": "Selected", "BLT lasso (replication)": "BLT lasso",
                                             "Leg 2 only, no regime": "Leg 2", "Leg 1 only, no regime": "Leg 1"})
    write(out / "oos_compact.tex", short,
          [("label", "Model", None), ("R2_EW_pct", "EW", "{:.2f}"),
           ("R2_VW_pct", "VW", "{:.2f}"), ("DM_stat", "DM", "{:.2f}"), ("DM_p", "$p$", fmt_p)],
          oos_short_notes(short["model"], leg1))
    sub = subperiod_table(oos)
    write(out / "oos_subperiods.tex", sub,
          [("label", "Model", None), ("period", "Period", None), ("R2_EW_pct", f"{R2} EW (\\%)", "{:.2f}"),
           ("R2_VW_pct", f"{R2} VW (\\%)", "{:.2f}")],
          [model_notes(sub["model"])] + SUBPERIOD_NOTES)
    if (res / "monthly_loss.csv").exists():
        compact, periods = subperiod_compact(oos, pd.read_csv(res / "monthly_loss.csv"))
        write(out / "subperiods_compact.tex", compact,
              [("label", "Model", None)] + [(c, h, "{:.2f}") for c, h in periods], notes=None)
    if (res / "selection.csv").exists():
        sel = selection_table(pd.read_csv(res / "selection.csv"))
        write(out / "selection.tex", sel,
              [("window", "Window", "{:.0f}"), ("test", "Test months", None), ("K", "$K$", "{:.0f}"),
               ("description", "Selected model", None), ("val_R2_pct", f"Val.\\ {R2} (\\%)", "{:.2f}"),
               ("best_val_R2_pct", "Best val.\\ (\\%)", "{:.2f}")],
              SELECTION_NOTES, align="rlr>{\\raggedright\\arraybackslash}p{0.48\\linewidth}rr")
    if (res / "ablation.csv").exists():
        ab = ablation_table(pd.read_csv(res / "ablation.csv"))
        write(out / "ablation.tex", ab,
              [("label", "Component", None), ("best_on_pct", "Best on (\\%)", "{:.2f}"),
               ("best_off_pct", "Best off (\\%)", "{:.2f}"), ("diff_pct", "Gain (pp)", "{:.2f}"),
               ("cw_p_value", "CW $p$", fmt_p), ("kept_share", "Kept", "{:.2f}")],
              ABLATION_NOTES)
        ab["short"] = ab["component"].map(lambda c: ABLATION_SHORT_LABELS.get(c, c))
        ab["kept_pct"] = 100 * ab["kept_share"]
        write(out / "ablation_compact.tex", ab,
              [("short", "Component", None), ("diff_pct", "Gain (pp)", "{:.2f}"), ("cw_p_value", "CW $p$", fmt_p),
               ("kept_pct", "Kept (\\%)", "{:.0f}")],
              ABLATION_SHORT_NOTES)
    if (res / "hyperparameters.csv").exists():
        hp = hyperparameter_table(pd.read_csv(res / "hyperparameters.csv", dtype={"value": str}))
        write(out / "hyperparameters.tex", hp,
              [("label", "Hyperparameter", None), ("value", "Value", None), ("n_windows", "Windows", "{:.0f}"),
               ("mean_best_val_R2_pct", f"Best val.\\ {R2} (\\%)", "{:.2f}"), ("gap_pp", "Gap (pp)", "{:.2f}"),
               ("share_selected", "Selected", "{:.2f}")],
              HYPERPARAMETER_NOTES)
    if (res / "trees.csv").exists() and len(trees := pd.read_csv(res / "trees.csv")):
        write(out / "trees.tex", tree_table(trees),
              [("max_leaves", "Max.\\ leaves", "{:.0f}"), ("growth", "Growth $\\lambda^{\\mathrm{var}}$", None),
               ("windows", "Windows", "{:.0f}"), ("grown_median", "Grown", "{:.0f}"),
               ("kept_median", "Kept", "{:.0f}"), ("kept_max", "Kept max.", "{:.0f}"),
               ("share_split", "Split", "{:.2f}")],
              TREE_NOTES)
    if (res / "lw_benchmark.csv").exists():
        write(out / "lw_benchmark.tex", lw_table(pd.read_csv(res / "lw_benchmark.csv")),
              [("window", "Window", "{:.0f}"), ("k", "$k$", "{:.0f}"), ("delta", "$\\delta$", "{:.2f}"),
               ("val_R2_pct", f"Val.\\ {R2} (\\%)", "{:.2f}")],
              LW_NOTES)
    csv = {n: pd.read_csv(res / f"{n}.csv") if (res / f"{n}.csv").exists() else None
           for n in ("selection", "ablation")}
    numbers = number_macros(oos, csv["selection"], csv["ablation"], leg1=leg1)
    extra = {n: pd.read_csv(res / f"{n}.csv") if (res / f"{n}.csv").exists() else None
             for n in ("monthly_loss", "regimes", "coefficient_stability", "breakdown", "trees")}
    if extra["monthly_loss"] is not None and csv["selection"] is not None:
        numbers += macro_lines(diagnostic_macros(extra["monthly_loss"], csv["selection"], extra["regimes"],
                                                 extra["coefficient_stability"], extra["breakdown"],
                                                 extra["trees"]))
    if args.build_log:
        if extra["monthly_loss"] is None:
            sys.exit(f"--build-log needs {res / 'monthly_loss.csv'}")
        numbers += macro_lines(coverage_macros(pd.read_csv(args.build_log), extra["monthly_loss"]))
    (out / "numbers.tex").write_text(numbers)
    print(f"tables written to {out}")


if __name__ == "__main__":
    main()
