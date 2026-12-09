"""A past-realized intraday-correlation diagnostic with explicit causal gap fill.

This benchmark matches the frequency of the supplied intraday correlation target.
It supplements the already declared daily-close Ledoit-Wolf/PCA comparisons; it is
not a replacement selected after inspecting portfolio performance. The archive's
monthly target estimate is assumed finalized at origin month-end and usable by
the first next-month execution close. Upstream publication/selection timing is
not independently certified by this downstream benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from saf.evaluation.labels import nullable_correlation_labels

MODEL_NAME = "intraday_persistence"
MODEL_DESCRIPTION = (
    "Previous-month realized intraday correlation with causal LW gap fill"
)


@dataclass
class IntradayPersistenceForecast:
    """Predictions before observing the current target, with raw dense matrix.

    ``frame`` preserves the supplied native rows and adds ``intraday_persistence``.
    ``correlation`` follows exactly the caller's asset order. It has unit diagonal,
    but mixing prior pairs with gap fills need not be PSD: use the same portfolio
    repair as every other correlation method. Accuracy scores use raw values.
    """

    frame: pd.DataFrame
    correlation: np.ndarray
    diagnostics: dict


def _numbers(values: pd.Series, name: str) -> np.ndarray:
    result = pd.to_numeric(values, errors="raise").to_numpy(
        dtype=float, na_value=np.nan
    )
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numbers.")
    return result


def _native_month(frame: pd.DataFrame) -> tuple[pd.Period, pd.Period, pd.MultiIndex]:
    """Validate timing/unique pairs without reading any realized target values."""
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("Use a nonempty native frame with unique column names.")
    if not {"month", "target_month", "i", "j"}.issubset(frame):
        raise ValueError("Native month, target_month, i and j are required.")
    origins = pd.PeriodIndex(frame.month, freq="M")
    targets = pd.PeriodIndex(frame.target_month, freq="M")
    if (
        origins.hasnans
        or targets.hasnans
        or origins.nunique() != 1
        or targets.nunique() != 1
    ):
        raise ValueError("Use exactly one observed origin and target month.")
    origin, target = origins[0], targets[0]
    if target != origin + 1:
        raise ValueError("The target month must immediately follow its origin.")
    values = np.column_stack([_numbers(frame[side], side) for side in ("i", "j")])
    if (
        (values <= 0).any()
        or (values >= 2**63).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("PERMNOs must be positive integer security identifiers.")
    values = values.astype(np.int64)
    if (values[:, 0] == values[:, 1]).any():
        raise ValueError("Exclude self-correlations from native pairs.")
    pairs = pd.MultiIndex.from_arrays(
        [
            np.minimum(values[:, 0], values[:, 1]),
            np.maximum(values[:, 0], values[:, 1]),
        ],
        names=["i", "j"],
    )
    if pairs.has_duplicates:
        raise ValueError("Duplicate unordered pair, including a reversed pair.")
    return origin, target, pairs


def _fallback_matrix(
    frame: pd.DataFrame, assets: list[str], fallback: np.ndarray
) -> tuple[np.ndarray, dict[int, int]]:
    """Require exactly the current archive names and a bounded symmetric fallback."""
    if len(assets) < 2:
        raise ValueError("Supply at least two distinct current-universe securities.")
    numeric = _numbers(pd.Series(assets), "assets")
    if (
        (numeric <= 0).any()
        or (numeric >= 2**63).any()
        or (numeric != np.floor(numeric)).any()
    ):
        raise ValueError("Asset names must be positive integer PERMNOs.")
    identifiers = numeric.astype(np.int64)
    if len(np.unique(identifiers)) != len(identifiers):
        raise ValueError("Asset identifiers must be unique.")
    native_names = set(frame.i.astype(np.int64)) | set(frame.j.astype(np.int64))
    if set(identifiers) != native_names:
        raise ValueError("Retain exactly the supplied current forecast universe.")
    matrix = np.asarray(fallback, dtype=float)
    n = len(assets)
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError(
            "Fallback correlation must be a finite current-universe square matrix."
        )
    if (
        not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
        or not np.allclose(np.diag(matrix), 1, rtol=0, atol=1e-12)
        or (np.abs(matrix) > 1 + 1e-12).any()
    ):
        raise ValueError(
            "Fallback requires symmetric correlations in [-1,1] and unit diagonal."
        )
    return np.clip(matrix.copy(), -1, 1), {
        int(stock): k for k, stock in enumerate(identifiers)
    }


class IntradayPersistenceBenchmark:
    """Stream a one-month persistence benchmark without reading future labels.

    Call ``forecast(current_frame, assets, causal_lw_matrix)`` first. Build every
    current allocation/predictor from that result. Only afterwards call
    ``observe(current_frame)`` to store its realized label for the following
    origin. ``forecast`` itself never accesses the current ``target`` column,
    so it also works before that outcome exists.

    The first call with no stored month uses LW on all observed pairs. Later
    forecasts require stored labels for exactly the current origin month: stale,
    same-target or future labels are errors rather than silent substitutes.
    Stored labels and returned matrices are copied, not views of input frames.
    """

    def __init__(self):
        self._month: pd.Period | None = None
        self._realized = pd.Series(dtype=float)
        self._source_pairs = 0
        self._missing_labels = 0

    @property
    def last_observed_target_month(self) -> pd.Period | None:
        return self._month

    @property
    def observed_pair_count(self) -> int:
        return len(self._realized)

    def forecast(
        self, frame: pd.DataFrame, assets: list[str], fallback_correlation: np.ndarray
    ) -> IntradayPersistenceForecast:
        """Return current-row forecasts plus a complete raw matrix, no target read.

        Missing *prior* pairs receive the supplied origin-available daily LW
        estimate. Pairs absent from the *current* archive also use that same LW
        fill in portfolio matrices, matching the other evaluation methods. They
        are never manufactured as additional accuracy observations.
        """
        origin, target, pairs = _native_month(frame)
        if self._month is not None and self._month != origin:
            direction = "future" if self._month > origin else "stale"
            raise ValueError(
                f"Stored {direction} labels are for {self._month}; require previous-month labels for {origin}."
            )
        if MODEL_NAME in frame:
            raise ValueError(
                f"The input already contains {MODEL_NAME}; do not overwrite producer forecasts."
            )
        matrix, positions = _fallback_matrix(frame, assets, fallback_correlation)
        ii = pairs.get_level_values("i").map(positions).to_numpy(dtype=int)
        jj = pairs.get_level_values("j").map(positions).to_numpy(dtype=int)
        inherited = (
            self._realized.reindex(pairs).to_numpy(dtype=float)
            if self._month is not None
            else np.full(len(frame), np.nan)
        )
        known = np.isfinite(inherited)
        forecasts = np.where(known, inherited, matrix[ii, jj])
        result = frame.copy(deep=True)
        result[MODEL_NAME] = forecasts
        matrix[ii, jj] = matrix[jj, ii] = forecasts
        np.fill_diagonal(matrix, 1)
        complete_pairs = len(assets) * (len(assets) - 1) // 2
        missing_current = complete_pairs - len(frame)
        missing_prior = int((~known).sum())
        diagnostics = {
            "asof_month": origin,
            "target_month": target,
            "model": MODEL_NAME,
            "description": MODEL_DESCRIPTION,
            "prior_realized_month": self._month,
            "history_available": self._month is not None and bool(len(self._realized)),
            "prior_month_recorded": self._month is not None,
            "n_assets": len(assets),
            "n_observed_pairs": len(frame),
            "n_complete_pairs": complete_pairs,
            "prior_archive_pairs": self._source_pairs,
            "prior_labelled_pairs": len(self._realized),
            "prior_missing_labels": self._missing_labels,
            "inherited_observed_pairs": int(known.sum()),
            "observed_pair_lw_fallbacks": missing_prior,
            "absent_current_pair_lw_fallbacks": missing_current,
            "total_portfolio_pair_lw_fallbacks": missing_prior + missing_current,
            "observed_pair_fallback_fraction": missing_prior / len(frame),
            "portfolio_pair_fallback_fraction": (missing_prior + missing_current)
            / complete_pairs,
            "availability_assumption": "Prior intraday target finalized by origin month-end and usable by the next execution close; upstream archive timing/selection remains conditional.",
        }
        return IntradayPersistenceForecast(result, matrix, diagnostics)

    def observe(self, frame: pd.DataFrame) -> None:
        """Retrospectively store this target's labels for the next forecast origin.

        Only unique increasing target months can be observed. Current label
        range is validated here, never by ``forecast``. Missing labels and source
        pairs remain absent from usable stored history. Even an entirely
        unlabelled month advances the observation date: the next forecast uses
        its causal fallback, never an older label presented as current history.
        """
        _, target, pairs = _native_month(frame)
        if "target" not in frame:
            raise ValueError(
                "Realized target labels are required only when observing a completed month."
            )
        if self._month is not None and target <= self._month:
            raise ValueError(
                "Observed target months must be strictly increasing and not repeated."
            )
        realized = nullable_correlation_labels(frame.target)
        known = np.isfinite(realized)
        self._realized = pd.Series(realized[known].copy(), index=pairs[known], copy=True)
        self._source_pairs = len(pairs)
        self._missing_labels = int((~known).sum())
        self._month = target
