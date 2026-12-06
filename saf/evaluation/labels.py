"""Validation of optional future outcomes, separate from required forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def nullable_correlation_labels(values: pd.Series, name: str = "target") -> np.ndarray:
    """Return labels as floats, retaining NaN without inventing an outcome.

    Missing future labels are legitimate. Known labels must still be finite
    correlations in [-1, 1]; infinity is an error rather than a missing label.
    This helper must never be used to relax validation of forecast inputs.
    """
    result = pd.to_numeric(values, errors="raise").to_numpy(
        dtype=float, na_value=np.nan
    )
    if np.isinf(result).any():
        raise ValueError(f"{name} must contain finite numbers or missing labels, never infinity.")
    known = np.isfinite(result)
    if ((result[known] < -1) | (result[known] > 1)).any():
        raise ValueError(f"Known {name} correlations must lie between -1 and 1 (in [-1,1]).")
    return result
