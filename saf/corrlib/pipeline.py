"""CorrelationForecaster: the rolling loop end to end (SPEC pipeline)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .assembly import matrices
from .evaluation.export import write_corrforecast_predictions
from .inputs.panel import Panel, validate_inputs
from .search.rolling import RollingRunner
from .search.space import SearchSpace


class CorrelationForecaster:
    """fit: search per usable window and forecast each test block once (no refit);
    predict: the concatenated projected test forecasts; evaluate: out of sample, once."""

    def __init__(self, panel: Panel, space: SearchSpace | None = None, windows: list[int] | None = None,
                 validate: bool = True, **runner_kw):
        if validate:
            validate_inputs(panel)
        self.panel, self.space = panel, space or SearchSpace()
        self.runner = RollingRunner(panel, self.space, windows, **runner_kw)

    def fit(self) -> "CorrelationForecaster":
        self.runner.run()
        return self

    def predict(self) -> pd.Series:
        """Projected test-block forecasts of the selected configurations (pair values)."""
        return pd.concat([r.test_pred for r in self.runner.results]).rename("corrlib")

    def predict_matrices(self) -> dict:
        """dict[origin month t] -> (assets, valid correlation matrix for target month t + 1)."""
        return matrices(self.predict())

    def evaluate(self, external: pd.DataFrame | None = None) -> dict:
        return self.runner.evaluate(external)

    def write_predictions(self, out_dir, corrforecast_run: str | Path | None = None) -> list[Path]:
        """corrforecast §5.4 files in corrlib's own folder (never inside the corrforecast run)."""
        preds = self.runner.predictions()
        wins = [w for w in self.panel.windows if w.window in {r.window for r in self.runner.results}]
        return write_corrforecast_predictions(out_dir, preds[["corrlib"]], self.panel.y.reindex(preds.index),
                                              wins, caps=self.panel.caps,
                                              forbidden=[corrforecast_run] if corrforecast_run else None)
