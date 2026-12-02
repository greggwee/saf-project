"""HAR benchmark: pooled OLS on RC_d, RC_w, RC_m (BLT; corrforecast's `HAR`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..names import HAR_COLS


class HARModel:
    """Pooled OLS with intercept on `har_cols`, predictions clipped to [-1, 1].

    The fit is computed exactly as corrforecast's `OLS` (train-moment
    standardisation, centred target, least squares), so forecasts agree to
    rounding error on the same rows.
    """

    def __init__(self, har_cols=HAR_COLS):
        self.har_cols = list(har_cols)

    def fit(self, X: pd.DataFrame, y: pd.Series, Z=None, regime=None) -> "HARModel":
        A = X[self.har_cols].to_numpy(np.float64)
        yv = y.to_numpy(np.float64)
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        ym = yv.mean()
        beta, *_ = np.linalg.lstsq((A - mu) / sd, yv - ym, rcond=None)
        self.coef_ = beta / sd
        self.intercept_ = float(ym - mu @ self.coef_)
        self.coef_std_ = beta
        return self

    def predict(self, X: pd.DataFrame, Z=None, regime=None) -> pd.Series:
        p = self.intercept_ + X[self.har_cols].to_numpy(np.float64) @ self.coef_
        return pd.Series(np.clip(p, -1.0, 1.0), index=X.index, name="HAR")
