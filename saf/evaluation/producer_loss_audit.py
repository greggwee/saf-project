"""Audit producer-reported correlation losses without inventing forecast matrices.

Producer ``t`` denotes the origin month; its outcomes belong to ``t+1``. The
producer's off-diagonal squared Frobenius loss counts each unordered pair twice.
Only Corrlib can be reconciled with native pair forecasts here. Other producers'
pair masks are unavailable and must remain explicitly uncertified.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import block_bootstrap_comparison

SUPPORT_STATUS = "Aggregate-only; producer model-specific pair support is unverified"


def _numbers(series, label):
    values = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{label} must be finite nonnegative loss/count values.")
    return values


def audit_producer_losses(
    shared_dir: Path,
    native_monthly_accuracy: pd.DataFrame,
    *,
    first_test_year: int = 2020,
    primary_model: str = "corrlib",
    benchmark_models: tuple[str, ...] = ("HAR", "blt_lasso", "persistence"),
    block_months: int = 12,
    repetitions: int = 5000,
    seed: int = 2026,
    reconciliation_tolerance: float = 5e-9,
) -> dict:
    """Return audited aggregate tables and metadata; pair support stays unknown.

    ``shared_dir`` contains monthly_loss.csv and optional oos.csv. Native input
    requires model,target_month,n_pairs,mse and optionally asof_month. Every
    producer origin must match one native Corrlib target minus one month.

    Normalization is ``Frobenius_squared_loss / (2*native_pair_count)``. This
    reproduces Corrlib's native pair MSPE within the declared tolerance. Applying
    that denominator to another aggregate does not prove equal pair coverage;
    all such metrics/intervals carry an unverified-support label. No matrix, ERP
    predictor or trading weights can be recovered from these aggregates.
    """
    shared_dir = Path(shared_dir)
    loss_path = shared_dir / "monthly_loss.csv"
    reported_path = shared_dir / "oos.csv"
    producer = pd.read_csv(loss_path)
    if producer.empty or "t" not in producer or producer.columns.has_duplicates:
        raise ValueError(
            "Producer losses need unique columns, origin t and model losses."
        )
    models = [name for name in producer if name != "t"]
    if primary_model not in models or "HAR" not in models:
        raise ValueError(
            "Producer losses need Corrlib and HAR columns for reconciliation."
        )
    if (
        not benchmark_models
        or len(set(benchmark_models)) != len(benchmark_models)
        or primary_model in benchmark_models
        or set(benchmark_models) - set(models)
    ):
        raise ValueError("Declare distinct available producer benchmark models.")
    if not np.isfinite(reconciliation_tolerance) or reconciliation_tolerance <= 0:
        raise ValueError("Use a positive finite native reconciliation tolerance.")
    if (
        not isinstance(block_months, int)
        or block_months < 1
        or not isinstance(repetitions, int)
        or repetitions < 50
    ):
        raise ValueError(
            "Use positive integer block months and at least50 bootstrap repetitions."
        )
    producer["asof_month"] = pd.PeriodIndex(producer.t, freq="M")
    if producer.asof_month.isna().any() or producer.asof_month.duplicated().any():
        raise ValueError("Producer origin months must be observed and unique.")
    producer["target_month"] = producer.asof_month + 1
    native = native_monthly_accuracy
    required = {"model", "target_month", "n_pairs", "mse"}
    if not required.issubset(native):
        raise ValueError("Native accuracy needs model,target_month,n_pairs,mse.")
    native = native.loc[native.model.eq(primary_model)].copy()
    native["target_month"] = pd.PeriodIndex(native.target_month, freq="M")
    if (
        native.empty
        or native.target_month.isna().any()
        or native.target_month.duplicated().any()
    ):
        raise ValueError("Need unique observed native Corrlib target months.")
    if "asof_month" in native:
        origin = pd.PeriodIndex(native.asof_month, freq="M")
        if not (origin + 1 == pd.PeriodIndex(native.target_month, freq="M")).all():
            raise ValueError("Native targets must follow their origin month.")
    native["n_pairs"] = _numbers(native.n_pairs, "Native pair counts")
    if (native.n_pairs <= 0).any() or (
        native.n_pairs != np.floor(native.n_pairs)
    ).any():
        raise ValueError("Native pair counts must be positive integers.")
    native["mse"] = _numbers(native.mse, "Native MSE")
    native = native[["target_month", "n_pairs", "mse"]].rename(
        columns={"mse": "native_mse"}
    )
    if set(producer.target_month) != set(native.target_month):
        raise ValueError(
            "Producer origins shifted by+1 must match ALL native target months."
        )
    combined = producer.merge(
        native, on="target_month", validate="one_to_one"
    ).sort_values("target_month")
    months = pd.PeriodIndex(combined.target_month, freq="M")
    if list(months) != list(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Producer/native history must have consecutive months.")
    for model in models:
        combined[model] = _numbers(combined[model], f"Producer {model} loss")
    reconstructed = combined[primary_model] / (2 * combined.n_pairs)
    difference = np.abs(reconstructed - combined.native_mse)
    if (difference > reconciliation_tolerance).any():
        raise ValueError(
            "Producer Corrlib does not reconcile to native MSE; check factor2, units, timing and coverage."
        )
    reconciliation = pd.DataFrame(
        {
            "asof_month": combined.asof_month,
            "target_month": combined.target_month,
            "n_pairs_native": combined.n_pairs.astype(int),
            "native_corrlib_mse": combined.native_mse,
            "producer_corrlib_frobenius_loss": combined[primary_model],
            "reconstructed_corrlib_mse": reconstructed,
            "absolute_mse_error": difference,
            "relative_mse_error": difference
            / np.maximum(np.abs(combined.native_mse), np.finfo(float).tiny),
            "passed": difference <= reconciliation_tolerance,
        }
    )
    monthly = []
    for model in models:
        loss = combined[model] / (2 * combined.n_pairs)
        monthly.append(
            pd.DataFrame(
                {
                    "model": model,
                    "asof_month": combined.asof_month,
                    "target_month": combined.target_month,
                    "n_pairs_native": combined.n_pairs.astype(int),
                    "frobenius_loss": combined[model],
                    "mse_using_native_pair_count": loss,
                    "rmse_using_native_pair_count": np.sqrt(loss),
                    "pair_support_verified": False,
                    "support_status": SUPPORT_STATUS,
                }
            )
        )
    monthly = pd.concat(monthly, ignore_index=True)
    test = monthly.loc[monthly.target_month.dt.year >= first_test_year]
    n_test = test.target_month.nunique()
    if n_test < max(12, block_months):
        raise ValueError(
            "Need at least12 common test months and a full bootstrap block."
        )
    summaries = []
    for scope, frame in [("all_archive_months", monthly), ("common_test", test)]:
        means = frame.groupby("model").mse_using_native_pair_count.mean()
        for model, part in frame.groupby("model", sort=True):
            value = float(means.loc[model])
            summaries.append(
                {
                    "scope": scope,
                    "model": model,
                    "n_months": len(part),
                    "n_pair_months_native": int(part.n_pairs_native.sum()),
                    "mean_frobenius_loss": float(part.frobenius_loss.mean()),
                    "mse_using_native_pair_count": value,
                    "rmse_using_native_pair_count": np.sqrt(value),
                    "relative_mse_vs_HAR": 1 - value / means.loc["HAR"]
                    if means.loc["HAR"] > 0
                    else np.nan,
                    "relative_mse_vs_corrlib": 1 - value / means.loc[primary_model]
                    if means.loc[primary_model] > 0
                    else np.nan,
                    "pair_support_verified": False,
                    "support_status": SUPPORT_STATUS,
                }
            )
    inference_input = test.rename(columns={"mse_using_native_pair_count": "mse"})
    intervals = []
    for benchmark in benchmark_models:
        result = block_bootstrap_comparison(
            inference_input, benchmark, block_months, repetitions, seed
        )
        result = result.loc[result.model.eq(primary_model)].copy()
        result = result.rename(
            columns={
                "mean_mse_difference": "mean_normalized_loss_difference",
                "fraction_months_lower_mse": "fraction_months_lower_normalized_loss",
            }
        )
        result["scope"] = "common_test"
        result["pair_support_verified"] = False
        result["support_status"] = SUPPORT_STATUS
        intervals.append(result)
    reported = None
    if reported_path.exists():
        reported = pd.read_csv(reported_path)
        if not {"model", "period", "R2_EW"}.issubset(reported):
            raise ValueError("Producer oos report needs model,period,R2_EW.")
        reported = reported.loc[reported.period.eq("full")]
        if reported.model.duplicated().any():
            raise ValueError("Producer full-sample R2 rows must be unique per model.")
        reported = reported.set_index("model")
    r2_rows = []
    har_total = float(combined.HAR.sum())
    for model in models:
        value = (
            1 - float(combined[model].sum()) / har_total if har_total > 0 else np.nan
        )
        published = (
            float(reported.loc[model, "R2_EW"])
            if reported is not None and model in reported.index
            else np.nan
        )
        if (
            reported is not None
            and model in reported.index
            and not np.isfinite(published)
        ):
            raise ValueError("A supplied producer full-sample R2 must be finite.")
        error = (
            abs(value - published) if np.isfinite([value, published]).all() else np.nan
        )
        if np.isfinite(error) and error > 1e-8:
            raise ValueError(
                "Producer pooled R2 is inconsistent with its reported monthly losses."
            )
        r2_rows.append(
            {
                "model": model,
                "reported_full_r2_ew": published,
                "reconstructed_pooled_r2_vs_HAR": value,
                "absolute_r2_error": error,
                "arithmetic_reconciled": bool(np.isfinite(error) and error <= 1e-8),
                "pair_support_verified": False,
                "interpretation": "Pooled aggregate ratio agrees arithmetically; this cannot prove identical pair masks",
            }
        )
    sources = {"monthly_loss.csv": sha256(loss_path.read_bytes()).hexdigest()}
    if reported_path.exists():
        sources["oos.csv"] = sha256(reported_path.read_bytes()).hexdigest()
    return {
        "tables": {
            "producer_monthly_normalized_loss": monthly,
            "producer_loss_summary": pd.DataFrame(summaries),
            "producer_loss_intervals": pd.concat(intervals, ignore_index=True),
            "producer_loss_reconciliation": reconciliation,
            "producer_reported_r2_reconciliation": pd.DataFrame(r2_rows),
        },
        "metadata": {
            "source_directory": str(shared_dir.resolve()),
            "source_sha256": sources,
            "native_accuracy_snapshot_sha256": sha256(
                native_monthly_accuracy.to_csv(index=False).encode()
            ).hexdigest(),
            "origin_month_rule": "Producer t is origin; native target=t+1; every month must reconcile without intersection filtering",
            "normalization": "Squared off-diagonal Frobenius loss / (2 * native Corrlib pair count)",
            "n_history_months": len(combined),
            "n_test_months": n_test,
            "primary_max_absolute_mse_error": float(difference.max()),
            "primary_max_relative_mse_error": float(
                reconciliation.relative_mse_error.max()
            ),
            "reconciliation_tolerance": reconciliation_tolerance,
            "pair_support_verified": False,
            "support_status": SUPPORT_STATUS,
            "limitations": [
                "The inspected producer metric applies each model's own nonmissing mask; its historical exact revision is unknown. Aggregate columns alone cannot certify identical pair support.",
                "Corrlib native reconciliation and pooled R2 agreement are strong arithmetic checks, not proof of another model's pair identities or counts.",
                "Equal-month normalized summaries differ from pooled pair-weighted producer R2; both are labeled separately.",
                "Producer persistence is not assumed identical to the new intraday-persistence-plus-LW-gap-fill diagnostic.",
                "No pair forecasts or matrices can be recovered from aggregate losses, so HAR/BLT ERP and portfolio backtests are unavailable.",
                "Intervals are conditional comparisons of normalized producer aggregates, not certified same-pair forecast-MSPE inference.",
                "The producer's reported DM tests are not independently reproduced from an aggregate table.",
            ],
        },
    }
