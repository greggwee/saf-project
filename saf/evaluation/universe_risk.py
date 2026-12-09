"""Causal shrinkage/PCA benchmarks for a changing, approximately 500-stock universe.

Missing observations are never used to remove forecast-universe securities. A
zero in the standardized design denotes an unavailable, mean-imputed observation,
not an invented zero realized investment return. See ``estimate_universe_risk``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class UniverseRisk:
    assets: list[str]
    annual_variances: np.ndarray
    correlations: dict[str, np.ndarray]
    diagnostics: pd.DataFrame
    signal_date: pd.Timestamp


def estimate_universe_risk(
    daily: pd.DataFrame,
    assets: list[str],
    asof: pd.Period,
    *,
    lookback: int = 252,
    shrinkage: float | None = None,
    n_factors: int = 5,
    min_variance_observations: int = 20,
) -> UniverseRisk:
    """Return two PSD correlation estimates and a common annual variance vector.

    Use the last ``lookback`` exchange sessions through origin month-end. Demean
    each observed stock history, fill unavailable demeaned observations with zero,
    and normalize each column to unit norm. Its Gram matrix is PSD even when
    histories differ. Columns with <2 observations/zero variation receive an
    independent unit-diagonal prior. By default classic Ledoit-Wolf estimates
    lambda on the standardized, mean-imputed past design and shrinks toward the
    identity. An explicit fixed lambda is also supported. PCA keeps the largest
    five eigencomponents of Gram and adds a diagonal residual, preserving unit
    stock variances. Neither benchmark fits to any forecast target outcome.

    Daily stock sample variances use available observations in that same window.
    With fewer than 20 observations (or a nonpositive estimate), use the median
    variance of adequately observed origin-universe stocks. Multiply by 252.
    Every fallback and observation count is returned at stock/month level.
    """
    asof = pd.Period(asof, freq="M")
    if (
        lookback < 2
        or (shrinkage is not None and not 0 < shrinkage <= 1)
        or n_factors < 1
        or min_variance_observations < 2
        or len(assets) < 2
        or len(set(assets)) != len(assets)
    ):
        raise ValueError("Invalid risk-estimation settings or asset identifiers.")
    if not isinstance(daily.index, pd.DatetimeIndex) or daily.index.has_duplicates:
        raise ValueError("Daily returns need unique exchange dates.")
    past = daily.loc[daily.index.to_period("M") <= asof].sort_index().tail(lookback)
    if len(past) < lookback:
        raise ValueError("The common exchange calendar needs a full estimation window.")
    x = past.reindex(columns=assets).to_numpy(dtype=float)
    if np.isinf(x).any() or (x[np.isfinite(x)] < -1).any():
        raise ValueError("Observed simple returns must be finite and >= -1.")
    observed = np.isfinite(x)
    counts = observed.sum(axis=0)
    means = np.divide(
        np.nansum(x, axis=0), counts, out=np.zeros(len(assets)), where=counts > 0
    )
    centered = np.where(observed, x - means, 0.0)
    sums = (centered**2).sum(axis=0)
    sample_vars = np.divide(
        sums, counts - 1, out=np.zeros(len(assets)), where=counts > 1
    )
    good_var = (counts >= min_variance_observations) & (sample_vars > 0)
    if not good_var.any():
        raise ValueError("No origin-universe stocks support a causal variance prior.")
    variance_prior = float(np.median(sample_vars[good_var]))
    variances = np.where(good_var, sample_vars, variance_prior) * 252
    norms = np.sqrt(sums)
    good_corr = (counts >= 2) & (norms > 0)
    standardized = np.divide(
        centered, norms, out=np.zeros_like(centered), where=norms[None, :] > 0
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        gram = standardized.T @ standardized
    if not np.isfinite(gram).all():
        raise FloatingPointError("Nonfinite standardized-history Gram matrix.")
    gram = np.clip((gram + gram.T) / 2, -1, 1)
    np.fill_diagonal(gram, 1.0)
    coefficient = shrinkage
    if coefficient is None:
        active = np.flatnonzero(good_corr)
        if len(active) < 2:
            coefficient = 1.0
        else:
            empirical = gram[np.ix_(active, active)]
            p, n = len(active), len(past)
            sum_squared = float(np.sum(empirical**2))
            delta = float(np.sum((empirical - np.eye(p)) ** 2) / p)
            row_norms = (standardized[:, active] ** 2).sum(axis=1) * n
            beta = (float(np.mean(row_norms**2)) - sum_squared) / (p * n)
            coefficient = 1.0 if delta <= 1e-30 else float(np.clip(beta / delta, 0, 1))
    shrink = (1 - coefficient) * gram + coefficient * np.eye(len(assets))
    values, vectors = np.linalg.eigh(gram)
    k = min(n_factors, len(assets) - 1)
    loadings = vectors[:, -k:] * np.sqrt(np.maximum(values[-k:], 0))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pca = loadings @ loadings.T
    pca += np.diag(np.maximum(1 - np.diag(pca), 0))
    pca /= np.sqrt(np.outer(np.diag(pca), np.diag(pca)))
    diagnostics = pd.DataFrame(
        {
            "asof_month": asof,
            "target_month": asof + 1,
            "stock": assets,
            "observations": counts,
            "missing_sessions": lookback - counts,
            "variance_prior_used": ~good_var,
            "independent_correlation_prior_used": ~good_corr,
            "annual_variance": variances,
            "variance_prior_annual": variance_prior * 252,
            "shrinkage_coefficient": coefficient,
        }
    )
    return UniverseRisk(
        assets,
        variances,
        {"shrinkage": shrink, "pca5": pca},
        diagnostics,
        past.index[-1],
    )


def archived_matrix(
    frame: pd.DataFrame, assets: list[str], column: str, fallback: np.ndarray
) -> tuple[np.ndarray, int]:
    """Place supplied native pairs into a matrix; fill absent cells causally.

    ``fallback`` must be an origin-available benchmark. Filling missing forecast
    cells does not manufacture realized accuracy targets: those stay unscored.
    """
    positions = {int(asset): k for k, asset in enumerate(assets)}
    ii = frame.i.map(positions).to_numpy()
    jj = frame.j.map(positions).to_numpy()
    if pd.isna(ii).any() or pd.isna(jj).any():
        raise ValueError(
            "Archive pair refers to a stock outside its declared universe."
        )
    ii, jj = ii.astype(int), jj.astype(int)
    unordered = np.sort(np.column_stack([ii, jj]), axis=1)
    if (ii == jj).any() or len(np.unique(unordered, axis=0)) != len(frame):
        raise ValueError("Archive requires unique unordered non-diagonal pairs.")
    values = frame[column].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (np.abs(values) > 1).any():
        raise ValueError("Archive correlations must be finite and in [-1, 1].")
    result = np.array(fallback, dtype=float, copy=True)
    if result.shape != (len(assets), len(assets)) or not np.isfinite(result).all():
        raise ValueError("Invalid causal fallback matrix.")
    result[ii, jj] = result[jj, ii] = values
    np.fill_diagonal(result, 1)
    return result, len(assets) * (len(assets) - 1) // 2 - len(frame)
