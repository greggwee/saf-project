"""End-to-end: search on the folds, refit, score the test window once."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .assembly import matrices, project_predictions
from .evaluation import frobenius_loss, relative_r2, report
from .inputs import Inputs
from .models import HARModel, ModelTreeRegressor, make_model
from .search import GridSearch, SearchResult


class CorrelationForecaster:
    def __init__(self, inp: Inputs, **search_kwargs):
        self.inp = inp
        self.search_kwargs = search_kwargs
        self._test_used = False

    def fit(self) -> "CorrelationForecaster":
        """Run the search, then refit the chosen configuration on every train and validation day."""
        self.result_: SearchResult = GridSearch(self.inp, **self.search_kwargs).run()
        self.fit_days_ = np.unique(np.concatenate([np.concatenate([tr, va]) for tr, va in self.inp.folds]))
        g = ModelTreeRegressor(**self.result_.grouping).fit(self.inp, self.fit_days_)
        params = dict(self.result_.params)
        mtp = self.search_kwargs.get("max_train_pairs")
        if self.result_.family in ("gbt", "rf", "hybrid") and mtp:
            params.setdefault("max_train_pairs", mtp)
        self.grouping_ = g
        self.model_ = make_model(self.result_.family, params, g).fit(self.inp, self.fit_days_)
        self.har_ = HARModel().fit(self.inp, self.fit_days_)
        return self

    def predict(self, days) -> pd.Series:
        """Projected pair predictions (correlation scale, valid matrices) for `days`."""
        return project_predictions(self.model_.predict(self.inp, days), "raw",
                                   chunk_days=self.search_kwargs.get("chunk_days", 50))

    def predict_matrices(self, days) -> dict:
        return matrices(self.model_.predict(self.inp, days))

    def evaluate_test(self) -> dict:
        """Score the held-out test window. Allowed exactly once."""
        if self._test_used:
            raise RuntimeError("the test window has already been used")
        if not len(self.inp.test_days):
            raise RuntimeError("no test days were given")
        self._test_used = True
        days = self.inp.test_days
        pred = self.predict(days)
        har = project_predictions(self.har_.predict(self.inp, days), "raw")
        y = self.inp.y.loc[pred.index]
        rows = self.inp.rows(days, require_y=False)
        part = self.grouping_.assign(self.inp, days, require_y=False)
        state = self.grouping_.pi_rows(self.inp, rows).argmax(1)
        return {
            "family": self.result_.family,
            "params": self.result_.params,
            "grouping": self.result_.grouping,
            "r2_rel": relative_r2(pred, har, y),
            "frobenius": frobenius_loss(pred, y),
            "frobenius_har": frobenius_loss(har, y),
            "report": report(pred, har, y, {"regime": state, "pool": part.labels}),
        }
