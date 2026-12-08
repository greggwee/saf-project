"""Memory-bounded accuracy and ERP aggregation of native pair-month archives.

The source contract is one row per observed unordered PERMNO pair, with columns
``month, target_month, i, j, target, cap_i, cap_j`` and one column per forecast
model. Correlations are dimensionless and capitalizations use any common unit.
Months are calendar months, without intraday timezone information. Incomplete
matrices are accepted: every model is scored on exactly the same observed pairs.
No missing pair or forecast is imputed and no future return is used here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

_NATIVE_COLUMNS = {"month", "target_month", "i", "j", "target", "cap_i", "cap_j"}
_BIN_EDGES = np.linspace(-1, 1, 11)


@dataclass
class _NativeMonth:
    asof_month: pd.Period
    target_month: pd.Period
    pairs: pd.MultiIndex
    realized: np.ndarray
    forecasts: dict[str, np.ndarray]
    pair_weights: np.ndarray


def _model_names(models: list[str], benchmark: str) -> list[str]:
    if not models or len(models) != len(set(models)):
        raise ValueError("Supply distinct, nonempty model names.")
    if any(
        not isinstance(name, str)
        or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None
        or name in _NATIVE_COLUMNS
        for name in models
    ):
        raise ValueError(
            "Model names must be valid identifiers outside the native metadata columns."
        )
    if benchmark not in models:
        raise ValueError(f"The benchmark {benchmark!r} has no forecasts.")
    return sorted(models)


def _finite_numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite numbers, without missing values.")
    return values


def _prepare_month(
    frame: pd.DataFrame, models: list[str], benchmark: str, cap_quantile: float
) -> _NativeMonth:
    names = _model_names(models, benchmark)
    if not np.isfinite(cap_quantile) or not 0 < cap_quantile <= 1:
        raise ValueError("cap_quantile must be in (0, 1].")
    if frame.columns.has_duplicates:
        raise ValueError("Native columns must have unique names.")
    missing = sorted((_NATIVE_COLUMNS | set(names)) - set(frame.columns))
    if missing:
        raise ValueError(f"Native pair-month data are missing columns: {missing}")
    if frame.empty:
        raise ValueError("Supply a nonempty native pair-month frame.")
    asof = pd.PeriodIndex(frame["month"], freq="M")
    target = pd.PeriodIndex(frame["target_month"], freq="M")
    if asof.isna().any() or target.isna().any():
        raise ValueError("Month columns cannot contain missing dates.")
    if asof.nunique() != 1 or target.nunique() != 1:
        raise ValueError(
            "Supply exactly one as-of month and one target month per update."
        )
    if target[0] != asof[0] + 1:
        raise ValueError("Every target_month must be one month after month.")

    ids = {}
    for name in ("i", "j"):
        values = _finite_numbers(frame, name)
        if (
            (values <= 0).any()
            or (values >= 2**63).any()
            or (values != np.floor(values)).any()
        ):
            raise ValueError(
                "Native stock identifiers must be positive integer PERMNOs."
            )
        ids[name] = values.astype(np.int64)
    if (ids["i"] == ids["j"]).any():
        raise ValueError("Exclude self-correlations from native pair-month data.")
    pairs = pd.MultiIndex.from_arrays(
        [np.minimum(ids["i"], ids["j"]), np.maximum(ids["i"], ids["j"])],
        names=["i", "j"],
    )
    if pairs.has_duplicates:
        raise ValueError("Duplicate unordered native pair, including a reversed pair.")

    correlations = {}
    for name in ("target", *names):
        values = _finite_numbers(frame, name)
        if ((values < -1) | (values > 1)).any():
            raise ValueError(f"{name} correlations must lie between -1 and 1.")
        correlations[name] = values

    cap_i, cap_j = (_finite_numbers(frame, f"cap_{side}") for side in ("i", "j"))
    caps = pd.DataFrame(
        {
            "stock": np.concatenate([ids["i"], ids["j"]]),
            "cap": np.concatenate([cap_i, cap_j]),
        }
    )
    if (caps["cap"] <= 0).any():
        raise ValueError("Supply positive as-of-month stock capitalizations.")
    cap_ranges = caps.groupby("stock", sort=True)["cap"].agg(["min", "max"])
    if (cap_ranges["min"] != cap_ranges["max"]).any():
        raise ValueError(
            "As-of capitalizations must be consistent for each stock across pairs."
        )
    stock_caps = cap_ranges["min"]
    stock_caps = stock_caps.clip(upper=stock_caps.quantile(cap_quantile))
    # A common scale cancels in the normalized pair products and prevents overflow.
    stock_caps = stock_caps / stock_caps.max()
    pair_weights = (
        stock_caps.reindex(ids["i"]).to_numpy()
        * stock_caps.reindex(ids["j"]).to_numpy()
    )
    if not np.isfinite(pair_weights).all() or pair_weights.sum() <= 0:
        raise ValueError(
            "Capitalizations did not produce finite positive total pair weight."
        )
    pair_weights /= pair_weights.sum()
    return _NativeMonth(
        asof[0],
        target[0],
        pairs,
        correlations.pop("target"),
        correlations,
        pair_weights,
    )


def _summarize_month(month: _NativeMonth) -> dict[str, pd.DataFrame]:
    records = []
    predictors = {
        "asof_month": month.asof_month,
        "target_month": month.target_month,
        "n_pairs": len(month.pairs),
    }
    for name, forecast in month.forecasts.items():
        error = forecast - month.realized
        mse = np.mean(error**2)
        records.append(
            {
                "model": name,
                "asof_month": month.asof_month,
                "target_month": month.target_month,
                "n_pairs": len(error),
                "mse": mse,
                "mae": np.mean(np.abs(error)),
                "bias": np.mean(error),
                "forecast_average": np.mean(forecast),
                "realized_average": np.mean(month.realized),
                "rmse": np.sqrt(mse),
            }
        )
        predictors[f"{name}_ew"] = np.mean(forecast)
        predictors[f"{name}_vw"] = np.dot(month.pair_weights, forecast)
    return {
        "model_metrics": pd.DataFrame(records),
        "premium_predictors": pd.DataFrame([predictors]),
    }


def summarize_native_month(
    frame: pd.DataFrame,
    models: list[str],
    benchmark: str,
    cap_quantile: float = 0.90,
) -> dict[str, pd.DataFrame]:
    """Summarize one native forecast month without expanding models into long rows.

    Returns ``model_metrics``, compatible with the existing monthly accuracy
    bootstrap, and ``premium_predictors``, a one-row ERP input containing
    ``asof_month, target_month, n_pairs, <model>_ew, <model>_vw``. EW averages
    the observed unique pairs. VW first caps each distinct stock's as-of market
    cap at ``cap_quantile``, then normalizes the products of the two stock caps
    across those same pairs. Realized market and risk-free returns must be
    joined separately, on target_month, before the existing ERP regressions.
    """
    return _summarize_month(_prepare_month(frame, models, benchmark, cap_quantile))


class NativeStatisticsAccumulator:
    """Accumulate exact original-suite diagnostics without storing pair-month rows.

    ``update(frame)`` accepts one complete observed month in any date order and
    returns its two small summary frames. ``finalize()`` returns the existing
    suite's accuracy tables and an ERP predictor panel. Memory scales with the
    number of distinct pairs times models, rather than all pair-months. Monthly
    metrics weight months equally; pair diagnostics weight a pair's observed
    months equally. Calibration uses the same ten fixed bins as accuracy.py.
    """

    def __init__(self, models: list[str], benchmark: str, cap_quantile: float = 0.90):
        self.models = _model_names(models, benchmark)
        if not np.isfinite(cap_quantile) or not 0 < cap_quantile <= 1:
            raise ValueError("cap_quantile must be in (0, 1].")
        self.benchmark = benchmark
        self.cap_quantile = cap_quantile
        self._months: set[pd.Period] = set()
        self._monthly: list[pd.DataFrame] = []
        self._predictors: list[pd.DataFrame] = []
        self._pairs = pd.MultiIndex.from_arrays([[], []], names=["i", "j"])
        self._counts = np.zeros(0, dtype=np.int64)
        self._loss_sums = {name: np.zeros((0, 3)) for name in self.models}
        # Each bin stores count, forecast sum and realized sum.
        self._calibration = {name: np.zeros((10, 3)) for name in self.models}

    def update(self, frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Validate and add one observed native month, rejecting repeated targets."""
        month = _prepare_month(frame, self.models, self.benchmark, self.cap_quantile)
        if month.target_month in self._months:
            raise ValueError(
                f"Target month {month.target_month} was already accumulated."
            )
        summary = _summarize_month(month)
        new_pairs = month.pairs.difference(self._pairs, sort=False)
        if len(new_pairs):
            self._pairs = self._pairs.append(new_pairs)
            self._counts = np.pad(self._counts, (0, len(new_pairs)))
            for name in self.models:
                self._loss_sums[name] = np.pad(
                    self._loss_sums[name], ((0, len(new_pairs)), (0, 0))
                )
        positions = self._pairs.get_indexer(month.pairs)
        self._counts[positions] += 1
        for name, forecast in month.forecasts.items():
            error = forecast - month.realized
            self._loss_sums[name][positions] += np.column_stack(
                [error**2, np.abs(error), error]
            )
            bins = pd.cut(forecast, bins=_BIN_EDGES, include_lowest=True).codes
            self._calibration[name][:, 0] += np.bincount(bins, minlength=10)
            self._calibration[name][:, 1] += np.bincount(
                bins, weights=forecast, minlength=10
            )
            self._calibration[name][:, 2] += np.bincount(
                bins, weights=month.realized, minlength=10
            )
        self._months.add(month.target_month)
        self._monthly.append(summary["model_metrics"].copy())
        self._predictors.append(summary["premium_predictors"].copy())
        return summary

    def finalize(self) -> dict[str, pd.DataFrame]:
        """Return summary tables; this is repeatable and does not close the stream."""
        if not self._months:
            raise ValueError("Accumulate at least one native month before finalizing.")
        monthly = pd.concat(self._monthly, ignore_index=True).sort_values(
            ["model", "target_month"], ignore_index=True
        )
        predictors = pd.concat(self._predictors, ignore_index=True).sort_values(
            "target_month", ignore_index=True
        )
        reference_mse = monthly.loc[monthly.model == self.benchmark, "mse"].mean()
        summary_rows, pair_frames, bin_rows = [], [], []
        stock_pairs = np.sort(
            np.array(self._pairs.tolist(), dtype=np.int64).astype(str), axis=1
        )
        intervals = pd.cut(
            np.array([0.0]), bins=_BIN_EDGES, include_lowest=True
        ).categories
        for name in self.models:
            scores = monthly.loc[monthly.model == name]
            mse = scores.mse.mean()
            summary_rows.append(
                {
                    "model": name,
                    "n_months": len(scores),
                    "n_unique_pairs": len(self._pairs),
                    "n_pair_months": int(scores.n_pairs.sum()),
                    "mse": mse,
                    "rmse": np.sqrt(mse),
                    "mae": scores.mae.mean(),
                    "bias": scores.bias.mean(),
                    "oos_r2_vs_benchmark": 1 - mse / reference_mse
                    if reference_mse > 0
                    else np.nan,
                }
            )
            means = self._loss_sums[name] / self._counts[:, None]
            pair_frames.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "stock_i": stock_pairs[:, 0],
                        "stock_j": stock_pairs[:, 1],
                        "n_months": self._counts.copy(),
                        "mse": means[:, 0],
                        "mae": means[:, 1],
                        "bias": means[:, 2],
                        "rmse": np.sqrt(means[:, 0]),
                    }
                )
            )
            for number, (count, forecast_sum, realized_sum) in enumerate(
                self._calibration[name]
            ):
                if count:
                    bin_rows.append(
                        {
                            "model": name,
                            "forecast_bin": intervals[number],
                            "n_pair_months": int(count),
                            "forecast_mean": forecast_sum / count,
                            "realized_mean": realized_sum / count,
                        }
                    )
        return {
            "monthly_accuracy": monthly,
            "accuracy_summary": pd.DataFrame(summary_rows),
            "pair_accuracy": pd.concat(pair_frames, ignore_index=True).sort_values(
                ["model", "stock_i", "stock_j"], ignore_index=True
            ),
            "calibration_bins": pd.DataFrame(bin_rows),
            "premium_predictors": predictors,
        }
