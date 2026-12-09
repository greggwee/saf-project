"""Tables, numbers and figures of the risk-management section from the risk runs.

Reads results/risk/<run>/ (analysis/run_risk_book.py) and results/risk/floor_study/
(analysis/run_risk_floor_study.py); writes paper/tables/risk_*.tex, paper/tables/risk_numbers.tex
(read as \res{risk:key}) and paper/figures/risk_*.pdf, used by paper/sections/risk_management.tex.

    python analysis/make_risk_paper.py --run results/risk/full_pit_leg2_floor0.1_2015_2026_s0 \
        --raw-run results/risk/full_pit_leg2_2015_2026_s0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from saf.risk import report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the run with the floored forecasts (the headline)")
    ap.add_argument("--raw-run", type=Path, default=None, help="the same run with forecasts as delivered")
    ap.add_argument("--floor-study", type=Path, default=Path("results/risk/floor_study"))
    ap.add_argument("--paper", type=Path, default=Path("paper"))
    a = ap.parse_args(argv)

    main_run = report.load_run(a.run)
    raw_run = report.load_run(a.raw_run) if a.raw_run else None
    floor = float(main_run.summary.get("min_eig", 0.0))
    sweep = pd.read_csv(a.floor_study / "sweep.csv") if (a.floor_study / "sweep.csv").exists() else None
    eig = pd.read_csv(a.floor_study / "eigenvalues.csv") if (a.floor_study / "eigenvalues.csv").exists() else None

    tables, figures = a.paper / "tables", a.paper / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (tables / "risk_ic_fit.tex").write_text(report.ic_fit_table())
    (tables / "risk_book.tex").write_text(report.book_table(main_run, raw_run, floor))
    (tables / "risk_by_year.tex").write_text(report.by_year_table(main_run))
    if main_run.race is not None:
        (tables / "risk_race.tex").write_text(report.horse_race_table(main_run))
    if sweep is not None:
        (tables / "risk_floor.tex").write_text(report.floor_table(sweep))
    (tables / "risk_numbers.tex").write_text(report.number_macros(main_run, raw_run, floor, sweep, eig))
    report.performance_figure(main_run).savefig(figures / "risk_performance.pdf")
    if sweep is not None and eig is not None:
        report.floor_figure(sweep, eig, floor).savefig(figures / "risk_floor.pdf")
    print(f"wrote risk tables to {tables} and figures to {figures}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
