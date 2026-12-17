import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_make_figures_script(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame({"window": [0, 1], "test": ["2015-01..2015-06", "2015-07..2015-12"], "val_R2": [0.1, 0.05],
                  "K": [2, 1], "hmm": [True, False], "tree": [False, True], "leg2": [True, True]}) \
        .to_csv(res / "selection.csv", index=False)
    pd.DataFrame({"window": [0, 1], "family": "blt_lasso", "val_R2": [0.08, 0.04]}).to_csv(res / "families.csv", index=False)
    d = pd.date_range("2014-12-01", "2015-05-31", freq="B")
    pd.DataFrame({"window": 0, "date": d, "K": 2, "p_top": np.linspace(0, 1, len(d))}).to_csv(res / "regime_path.csv", index=False)
    pd.DataFrame({"model": ["corrlib", "blt_lasso"], "period": "full", "R2_EW": [0.03, -0.01],
                  "DM_p": [0.2, 0.7]}).to_csv(res / "oos.csv", index=False)
    pd.DataFrame({"t": pd.date_range("2014-12-31", periods=12, freq="ME"), "HAR": 1.0, "corrlib": 0.9,
                  "blt_lasso": 1.1}).to_csv(res / "monthly_loss.csv", index=False)
    pd.DataFrame({"hyperparameter": ["K", "K", "psd"], "value": ["1", "2", "True"], "mean_gap_to_best": [0.0, 0.01, 0.0],
                  "share_selected": [0.5, 0.5, 1.0]}).to_csv(res / "hyperparameters.csv", index=False)
    out = tmp_path / "figures"
    subprocess.run([sys.executable, str(ROOT / "analysis/make_figures.py"), "--results", str(res), "--out", str(out)],
                   check=True)
    assert {p.name for p in out.glob("*.pdf")} == {"selection.pdf", "oos_r2.pdf", "cumulative_loss.pdf",
                                                   "hyperparameters.pdf"}


def test_leg2_figures_and_tables(tmp_path):
    """The leg2 run's extra outputs: both benchmarks in oos.csv, trees.csv and lw_benchmark.csv."""
    res = tmp_path / "results"
    res.mkdir()
    pd.DataFrame({"model": ["HAR", "corrlib", "LW", "leg2_denoised"], "period": "full",
                  "R2_EW": [np.nan, 0.03, 0.17, 0.01], "R2_VW": [np.nan, 0.02, 0.1, 0.0],
                  "R2_EW_LW": [-0.2, -0.16, 0.0, -0.18], "R2_VW_LW": [-0.1, -0.08, 0.0, -0.1],
                  "DM_stat": [np.nan, 1.0, -1.4, 0.5], "DM_p": [np.nan, 0.2, 0.1, 0.6], "T": [np.nan, 6, 6, 6],
                  "BLT_DM_EW": [np.nan, 2.0, 5.0, 1.0], "BLT_DM_EW_p": [np.nan, 0.02, 0.0, 0.16]}) \
        .to_csv(res / "oos.csv", index=False)
    rows = [{"window": w, "config": f"regime=hmm2 L2[L={cap},mp=500,pen-splits(var={g}),var={g}]",
             "max_leaves": cap, "state": s, "grown_leaves": 40, "leaves": 1 + w}
            for w in (0, 1) for cap in (100, 500) for g in ("0", "0.01") for s in (0, 1)]
    pd.DataFrame(rows).to_csv(res / "trees.csv", index=False)
    pd.DataFrame({"window": [0, 1], "k": [252, 63], "delta": [0.15, 0.3], "val_R2_vs_HAR": [0.16, 0.1]}) \
        .to_csv(res / "lw_benchmark.csv", index=False)
    figs, tabs = tmp_path / "figures", tmp_path / "tables"
    for script, out in (("make_figures.py", figs), ("make_tables.py", tabs)):
        subprocess.run([sys.executable, str(ROOT / "analysis" / script), "--results", str(res), "--out", str(out)],
                       check=True)
    assert {"oos_r2.pdf", "tree_sizes.pdf"} <= {p.name for p in figs.glob("*.pdf")}
    assert {"oos.tex", "trees.tex", "lw_benchmark.tex"} <= {p.name for p in tabs.glob("*.tex")}
    oos = (tabs / "oos.tex").read_text()
    assert "EW vs LW" in oos and "-16.00" in oos and "LW shrinkage" in oos
    trees = (tabs / "trees.tex").read_text()
    assert "0.01" in trees and "Kept" in trees
