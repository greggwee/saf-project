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
