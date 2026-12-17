"""Prespecified paired strategy comparisons for the full archived universe.

Inputs are realized decimal daily portfolio returns with naive exchange dates.
This module never chooses portfolio rules or changes the allocation sample. Its
intervals describe previously inspected history, not an independent holdout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from saf.evaluation.risk_statistics import paired_portfolio_interval

FAMILIES = ("maxdiv", "erc", "momentum_vol10")
BENCHMARKS = ("shrinkage", "pca5")


def _identifiers(values, name):
    if (
        not values
        or len(set(values)) != len(values)
        or any(not isinstance(x, str) or not x.strip() or "__" in x for x in values)
    ):
        raise ValueError(f"Supply distinct, nonempty {name} identifiers without '__'.")
    return tuple(values)


def _validate_common_panel(daily, families, benchmarks):
    required = {"date", "strategy", "net_return", "risk_free_return"}
    if not required.issubset(daily):
        raise ValueError("Need dated daily strategy net returns and risk-free returns.")
    names = [
        f"{family}__{model}"
        for family in families
        for model in ("corrlib", *benchmarks)
    ]
    selected = daily.loc[daily.strategy.isin(names)].copy()
    if set(selected.strategy) != set(names):
        raise ValueError(
            "Every declared family and model needs a complete daily ledger."
        )
    selected["date"] = pd.to_datetime(selected.date)
    if selected.date.isna().any() or selected.duplicated(["strategy", "date"]).any():
        raise ValueError("Strategy dates must be observed and unique.")
    values = selected[["net_return", "risk_free_return"]].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values[:, 0] < -1).any()
        or (values[:, 1] <= -1).any()
    ):
        raise ValueError(
            "Strategy and risk-free returns must be finite decimal returns."
        )
    parts = {
        name: part.sort_values("date").set_index("date")
        for name, part in selected.groupby("strategy")
    }
    reference = parts[names[0]]
    for part in parts.values():
        if not part.index.equals(reference.index):
            raise ValueError(
                "All declared families and models must share the exact calendar."
            )
        if not np.allclose(
            part.risk_free_return, reference.risk_free_return, rtol=0, atol=1e-14
        ):
            raise ValueError(
                "All declared families and models must share the same risk-free return."
            )
    return selected, parts


def _risk_diagnostics(part, target):
    annual_vol = float(part.net_return.std(ddof=1) * np.sqrt(252))
    if target is None:
        return annual_vol, np.nan, np.nan, np.nan
    monthly = part.net_return.groupby(part.index.to_period("M")).std(ddof=1) * np.sqrt(
        252
    )
    error = monthly - target
    return (
        annual_vol,
        annual_vol - target,
        float(error.abs().mean()),
        float(np.sqrt(np.mean(error**2))),
    )


def compare_universe_strategies(
    daily: pd.DataFrame,
    families: tuple[str, ...] = FAMILIES,
    benchmarks: tuple[str, ...] = BENCHMARKS,
    *,
    block_months: int = 12,
    repetitions: int = 2000,
    seed: int = 2026,
    target_volatility: float = 0.10,
) -> pd.DataFrame:
    """Compare Corrlib with each benchmark within every declared strategy.

    Returns one row per family/benchmark. Positive Sharpe differences favor
    Corrlib; volatility ratios below one mean lower Corrlib realized volatility.
    All methods and families must cover identical dates and RF. Controls such as
    fixed momentum/equal weight are allowed but do not enter these six primary
    comparisons. The existing paired month-block bootstrap supplies both nominal
    95% and Bonferroni familywise-95% Sharpe intervals, using the same random draws.

    Volatility ratios are nominal-95% diagnostics, not extra primary tests. For
    ``momentum_vol10``, also report full-period annual-volatility minus target and
    monthly annual-volatility MAE/RMSE around the target. No-leverage cash clipping
    means hitting the target is not guaranteed even with perfect forecasts.
    """
    families = _identifiers(families, "family")
    benchmarks = _identifiers(benchmarks, "benchmark")
    if "corrlib" in benchmarks:
        raise ValueError("Corrlib cannot also be its own benchmark.")
    if not np.isfinite(target_volatility) or target_volatility <= 0:
        raise ValueError("Use a positive finite annual volatility target.")
    selected, parts = _validate_common_panel(daily, families, benchmarks)
    n_comparisons = len(families) * len(benchmarks)
    familywise_level = 1 - 0.05 / n_comparisons
    results = []
    for family in families:
        for benchmark in benchmarks:
            nominal = paired_portfolio_interval(
                selected,
                family,
                benchmark,
                block_months,
                repetitions,
                seed,
                confidence_level=0.95,
            )
            adjusted = paired_portfolio_interval(
                selected,
                family,
                benchmark,
                block_months,
                repetitions,
                seed,
                confidence_level=familywise_level,
            )
            target = target_volatility if family == "momentum_vol10" else None
            row = {
                **nominal,
                "familywise_comparisons": n_comparisons,
                "familywise_interval_confidence": familywise_level,
                "familywise_sharpe_ci_low": adjusted["sharpe_ci_low"],
                "familywise_sharpe_ci_high": adjusted["sharpe_ci_high"],
                "annual_volatility_target": target,
                "analysis_status": "Exploratory; frozen rules on previously inspected history",
            }
            for model, suffix in [("corrlib", "corrlib"), (benchmark, "benchmark")]:
                diagnostics = _risk_diagnostics(parts[f"{family}__{model}"], target)
                for key, value in zip(
                    [
                        "annual_volatility",
                        "annual_vol_target_error",
                        "monthly_vol_target_mae",
                        "monthly_vol_target_rmse",
                    ],
                    diagnostics,
                    strict=True,
                ):
                    row[f"{key}_{suffix}"] = value
            results.append(row)
    return pd.DataFrame(results)
