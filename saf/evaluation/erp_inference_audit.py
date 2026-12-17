"""Paired uncertainty for archived monthly equity-premium forecasts.

Inputs are decimal monthly excess-return predictions and subsequently observed
outcomes. Positive loss gains mean lower model MSPE. No forecast is fitted and
no trading rule is selected here. HAC and block-bootstrap inference is an
exploratory approximation on already inspected history, not fresh holdout proof.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _prepare(predictions, primary, benchmarks, weightings, min_months):
    required = {
        "target_month",
        "predictor",
        "actual_excess_return",
        "predicted_excess_return",
        "historical_mean_forecast",
    }
    if not required.issubset(predictions):
        raise ValueError(
            "Need monthly predictor, actual excess return, forecast and mean benchmark."
        )
    names = (primary, *benchmarks)
    if len(set(names)) != len(names) or not primary or not benchmarks:
        raise ValueError("Primary and benchmark models must be distinct and nonempty.")
    if (
        not weightings
        or len(set(weightings)) != len(weightings)
        or set(weightings) - {"ew", "vw"}
    ):
        raise ValueError("Choose distinct EW/VW weighting identifiers.")
    expected = {f"{name}_{weighting}" for name in names for weighting in weightings}
    selected = predictions.loc[predictions.predictor.isin(expected)].copy()
    if set(selected.predictor) != expected:
        raise ValueError("Every declared model and weighting needs forecasts.")
    selected["target_month"] = pd.PeriodIndex(selected.target_month, freq="M")
    if (
        selected.target_month.isna().any()
        or selected.duplicated(["predictor", "target_month"]).any()
    ):
        raise ValueError(
            "Forecast target months must be observed and unique per predictor."
        )
    if {"asof_month", "fit_through_month"}.issubset(selected):
        for name in ["asof_month", "fit_through_month"]:
            selected[name] = pd.PeriodIndex(selected[name], freq="M")
            if selected[name].isna().any():
                raise ValueError("Forecast information dates must be observed.")
        if (
            not (selected.target_month == selected.asof_month + 1).all()
            or not (selected.fit_through_month <= selected.asof_month).all()
        ):
            raise ValueError("Forecast fitting must precede the target month.")
    for name in [
        "actual_excess_return",
        "predicted_excess_return",
        "historical_mean_forecast",
    ]:
        selected[name] = pd.to_numeric(selected[name], errors="raise")
        if not np.isfinite(selected[name]).all():
            raise ValueError(
                "ERP outcomes and forecasts must be finite decimal returns."
            )
    parts = {
        name: part.sort_values("target_month").set_index("target_month")
        for name, part in selected.groupby("predictor", sort=True)
    }
    reference = parts[f"{primary}_{weightings[0]}"]
    months = reference.index
    if len(months) < min_months or list(months) != list(
        pd.period_range(months[0], months[-1], freq="M")
    ):
        raise ValueError(
            "Need enough consecutive monthly forecasts for the declared HAC/block settings."
        )
    for part in parts.values():
        if not part.index.equals(months):
            raise ValueError("All ERP methods need the identical monthly sample.")
        for name in ["actual_excess_return", "historical_mean_forecast"]:
            if not np.allclose(part[name], reference[name], rtol=0, atol=1e-14):
                raise ValueError(
                    "All methods need identical outcomes and historical-mean benchmarks."
                )
    return parts, months


def _hac_mean(values, lags):
    """Bartlett/Newey-West variance of a sample mean, using divisor T.

    This equals an intercept-only OLS HAC covariance with use_correction=False.
    Normal-approximation tests are DM-style paired-loss diagnostics; no claim is
    made to reproduce the paper's unspecified finite-sample ERP DM implementation.
    """
    x = np.asarray(values, dtype=float)
    count, mean = len(x), float(np.mean(x))
    centered = x - mean
    long_run_variance = float(centered @ centered) / count
    for lag in range(1, lags + 1):
        covariance = float(centered[lag:] @ centered[:-lag]) / count
        long_run_variance += 2 * (1 - lag / (lags + 1)) * covariance
    se = np.sqrt(max(0.0, long_run_variance) / count)
    scale = max(float(np.max(np.abs(x))), np.finfo(float).tiny)
    if se <= np.finfo(float).eps * scale:
        zero = bool(np.all(x == 0))
        return {
            "mean_mspe_gain": mean,
            "hac_standard_error": se,
            "hac_statistic": 0.0 if zero else np.nan,
            "p_equal_accuracy_two_sided": 1.0 if zero else np.nan,
            "p_model_lower_mspe_one_sided": 1.0 if zero else np.nan,
            "hac_ci_95_low": 0.0 if zero else np.nan,
            "hac_ci_95_high": 0.0 if zero else np.nan,
            "hac_status": "identical_losses"
            if zero
            else "degenerate_loss_difference_no_valid_HAC_pvalue",
        }
    statistic = mean / se
    width = norm.ppf(0.975) * se
    return {
        "mean_mspe_gain": mean,
        "hac_standard_error": se,
        "hac_statistic": statistic,
        "p_equal_accuracy_two_sided": float(2 * norm.sf(abs(statistic))),
        "p_model_lower_mspe_one_sided": float(norm.sf(statistic)),
        "hac_ci_95_low": mean - width,
        "hac_ci_95_high": mean + width,
        "hac_status": "normal_approximation_HAC",
    }


def _holm(values):
    """Holm-adjust one fixed comparison family; untestable rows consume a slot."""
    raw = np.asarray(values, dtype=float)
    safe = np.where(np.isfinite(raw), raw, 1.0)
    order = np.argsort(safe, kind="stable")
    adjusted = np.empty(len(raw))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(raw) - rank) * safe[index]))
        adjusted[index] = running
    adjusted[~np.isfinite(raw)] = np.nan
    return adjusted


def _indices(count, block_months, repetitions, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, count, size=(repetitions, int(np.ceil(count / block_months)))
    )
    return ((starts[:, :, None] + np.arange(block_months)) % count).reshape(
        repetitions, -1
    )[:, :count]


def _block_interval(values, indices):
    draws = np.asarray(values)[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"block_ci_95_low": float(low), "block_ci_95_high": float(high)}


def audit_erp_predictions(
    predictions: pd.DataFrame,
    *,
    primary_model: str = "corrlib",
    benchmark_models: tuple[str, ...] = ("shrinkage", "pca5", "intraday_persistence"),
    weightings: tuple[str, ...] = ("ew", "vw"),
    hac_lags: int = 6,
    block_months: int = 12,
    repetitions: int = 2000,
    seed: int = 2026,
) -> dict[str, pd.DataFrame]:
    """Compare matched ERP losses; return pairwise and historical-mean tables.

    Pairwise rows use d_t=(y-f_benchmark)^2-(y-f_primary)^2: positive favors the
    primary model. HAC6 normal tests, Holm-adjusted p-values across the declared
    EW/VW benchmark family, and paired circular-month bootstrap CIs are reported.

    Every selected method is also compared with the prevailing mean by raw MSPE
    gain and a paired block CI. No Clark-West p-value is reported: the annual
    coefficient refit and monthly-updating mean do not have identical estimation
    windows, so exact standard nested-model assumptions are not established.
    Bootstrap intervals condition on the archived forecast paths; they do not
    refit models, repair universe selection, or account for prior strategy search.
    """
    if (
        not isinstance(hac_lags, int)
        or hac_lags < 0
        or not isinstance(block_months, int)
        or block_months < 1
    ):
        raise ValueError(
            "Use nonnegative integer HAC lags and positive integer block months."
        )
    if not isinstance(repetitions, int) or repetitions < 50:
        raise ValueError("Use at least 50 bootstrap repetitions.")
    parts, months = _prepare(
        predictions,
        primary_model,
        benchmark_models,
        weightings,
        max(12, hac_lags + 2, block_months),
    )
    indices = _indices(len(months), block_months, repetitions, seed)
    losses = {}
    for name, part in parts.items():
        try:
            with np.errstate(over="raise", invalid="raise"):
                losses[name] = (
                    part.actual_excess_return.to_numpy()
                    - part.predicted_excess_return.to_numpy()
                ) ** 2
        except FloatingPointError as exc:
            raise ValueError(
                "ERP return scale produced nonfinite squared errors."
            ) from exc
    paired = []
    for weighting in weightings:
        primary_name = f"{primary_model}_{weighting}"
        model_loss = losses[primary_name]
        for benchmark in benchmark_models:
            reference_loss = losses[f"{benchmark}_{weighting}"]
            difference = reference_loss - model_loss
            paired.append(
                {
                    "model": primary_model,
                    "benchmark": benchmark,
                    "weighting": weighting,
                    "n_months": len(months),
                    "model_mspe": float(model_loss.mean()),
                    "benchmark_mspe": float(reference_loss.mean()),
                    "relative_mspe_improvement": 1
                    - model_loss.mean() / reference_loss.mean()
                    if reference_loss.mean() > 0
                    else np.nan,
                    **_hac_mean(difference, hac_lags),
                    **_block_interval(difference, indices),
                    "hac_lags": hac_lags,
                    "block_months": block_months,
                    "bootstrap_repetitions": repetitions,
                }
            )
    pairwise = pd.DataFrame(paired)
    pairwise["holm_p_model_lower_mspe"] = _holm(pairwise.p_model_lower_mspe_one_sided)
    pairwise["holm_p_equal_accuracy"] = _holm(pairwise.p_equal_accuracy_two_sided)
    pairwise["comparison_family_size"] = len(pairwise)
    historical = []
    for name, part in parts.items():
        try:
            with np.errstate(over="raise", invalid="raise"):
                reference_loss = (
                    part.actual_excess_return.to_numpy()
                    - part.historical_mean_forecast.to_numpy()
                ) ** 2
        except FloatingPointError as exc:
            raise ValueError(
                "ERP mean-benchmark scale produced nonfinite squared errors."
            ) from exc
        difference = reference_loss - losses[name]
        historical.append(
            {
                "predictor": name,
                "n_months": len(months),
                "model_mspe": float(losses[name].mean()),
                "historical_mean_mspe": float(reference_loss.mean()),
                "oos_r2_vs_historical_mean": 1
                - losses[name].mean() / reference_loss.mean()
                if reference_loss.mean() > 0
                else np.nan,
                "mean_mspe_gain": float(difference.mean()),
                **_block_interval(difference, indices),
                "block_months": block_months,
                "bootstrap_repetitions": repetitions,
                "interpretation": "Conditional raw forecast-loss interval; not a Clark-West test or slope significance test",
            }
        )
    return {
        "erp_pairwise_inference": pairwise,
        "erp_mean_benchmark_inference": pd.DataFrame(historical),
    }
