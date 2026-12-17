"""Retrospective factor, period and dependence checks for the full-universe study.

These functions never build holdings or select strategy parameters. They consume
the already executed daily ledgers, retain every supplied strategy, and report
unfavorable as well as favorable diagnostics. Dates are naive exchange-session
dates and all returns/factors are decimal simple returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from saf.evaluation.strategy_attribution import (
    FACTOR_COLUMNS,
    FIT_KIND,
    _dates,
    _finite_columns,
    _monthly_returns,
)
from saf.evaluation.universe_strategy_statistics import compare_universe_strategies


def _panel(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate exact shared dates/RF using the established monthly aggregator."""
    monthly = _monthly_returns(daily)
    frame = daily[["date", "strategy", "net_return", "risk_free_return"]].copy()
    frame["date"] = pd.to_datetime(frame.date)
    frame["strategy"] = frame.strategy.astype(str)
    frame[["net_return", "risk_free_return"]] = frame[
        ["net_return", "risk_free_return"]
    ].astype(float)
    frame = frame.sort_values(["strategy", "date"]).reset_index(drop=True)
    return frame, monthly


def _comparisons(names, benchmarks=None) -> list[tuple[str, str, str, str]]:
    """Enumerate complete Corrlib-versus-benchmark families, without intersecting."""
    names = set(names)
    families = sorted(
        name.removesuffix("__corrlib") for name in names if name.endswith("__corrlib")
    )
    if benchmarks is None:
        benchmarks = sorted(
            {
                name.rsplit("__", 1)[1]
                for name in names
                if "__" in name and name.rsplit("__", 1)[0] in families
            }
            - {"corrlib"}
        )
    if len(set(benchmarks)) != len(benchmarks) or "corrlib" in benchmarks:
        raise ValueError("Use distinct benchmark identifiers other than corrlib.")
    result = []
    for family in families:
        for benchmark in benchmarks:
            candidate, reference = f"{family}__corrlib", f"{family}__{benchmark}"
            if reference not in names:
                raise ValueError(
                    f"Missing matched family/benchmark ledger {reference}."
                )
            result.append((family, benchmark, candidate, reference))
    return result


def _factor_design(monthly, factors, hac_lags):
    if (
        not isinstance(hac_lags, (int, np.integer))
        or isinstance(hac_lags, bool)
        or hac_lags < 0
    ):
        raise ValueError("HAC lags must be a nonnegative integer.")
    months = pd.PeriodIndex(sorted(monthly.month.unique()), freq="M")
    if len(months) < 24 or hac_lags >= len(months):
        raise ValueError(
            "Need at least 24 months and fewer HAC lags than observations."
        )
    if list(months) != list(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Factor attribution requires consecutive analysis months.")
    required = ["date", *FACTOR_COLUMNS, "rf"]
    if not set(required).issubset(factors) or factors.empty:
        raise ValueError("Need monthly date,mktrf,smb,hml,umd,rf in decimal units.")
    factor = factors[required].copy()
    factor["date"] = _dates(factor.date, "Factor dates")
    factor["month"] = factor.date.dt.to_period("M")
    if factor.month.duplicated().any():
        raise ValueError("Duplicate monthly factor observations.")
    _finite_columns(factor, [*FACTOR_COLUMNS, "rf"], "Monthly factors")
    factor = factor.set_index("month")
    if not set(months).issubset(factor.index):
        raise ValueError(
            "Missing factor months; do not silently drop portfolio months."
        )
    factor = factor.loc[months]
    if (factor.rf <= -1).any():
        raise ValueError("Monthly RF must exceed -1 in decimal units.")
    funding = monthly.pivot(
        index="month", columns="strategy", values="risk_free_return"
    ).reindex(months)
    if not np.allclose(
        funding.to_numpy(), factor.rf.to_numpy()[:, None], rtol=0, atol=1e-10
    ):
        raise ValueError("Compounded ledger RF differs from native factor RF.")
    design = sm.add_constant(factor[FACTOR_COLUMNS], has_constant="add")
    if np.linalg.matrix_rank(design.to_numpy()) != len(FACTOR_COLUMNS) + 1:
        raise ValueError("Four-factor design must have full column rank.")
    return months, factor, design


def four_factor_diagnostics(
    daily: pd.DataFrame,
    factors: pd.DataFrame,
    *,
    hac_lags: int = 6,
    benchmarks: tuple[str, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    """Fit Carhart-style regressions and matched active spreads, with HAC intervals.

    Monthly portfolio returns compound the original daily net returns and then
    subtract the compounded ledger RF once. Native factor RF must match that
    funding return. Active responses are monthly Core return minus matched
    benchmark return; RF cancels and is never subtracted again. Every factor
    coefficient has a monthly-regression 95% normal HAC interval. Summary alpha
    and its limits multiply the monthly intercept by 12 (not compounding).
    """
    _, monthly = _panel(daily)
    months, _, design = _factor_design(monthly, factors, hac_lags)
    net = monthly.pivot(index="month", columns="strategy", values="net_return").reindex(
        months
    )
    rf = monthly.pivot(
        index="month", columns="strategy", values="risk_free_return"
    ).reindex(months)
    comparisons = _comparisons(net.columns, benchmarks)
    summaries, coefficients = [], []

    def fit_response(response, identifiers):
        if np.ptp(response.to_numpy()) <= 1e-14:
            estimates = pd.Series(
                [float(response.mean()), 0, 0, 0, 0], index=design.columns
            )
            standard_errors = estimates * 0
            bounds = pd.DataFrame({0: estimates, 1: estimates})
            tvalues = estimates * np.nan
            adjusted_r2 = np.nan
            status = "Constant response; t statistics and adjusted R2 undefined"
        else:
            fit = sm.OLS(response, design, missing="raise").fit(
                cov_type="HAC",
                cov_kwds={"maxlags": int(hac_lags), "use_correction": False},
                use_t=False,
            )
            estimates, standard_errors = fit.params, fit.bse
            bounds, tvalues = fit.conf_int(alpha=0.05), fit.tvalues
            adjusted_r2 = float(fit.rsquared_adj)
            status = (
                "Retrospective normal HAC inference; not out-of-sample alpha evidence"
            )
        common = {
            **identifiers,
            "n_months": len(months),
            "hac_lags": int(hac_lags),
            "fit_kind": FIT_KIND,
            "inference_status": status,
        }
        for term in design.columns:
            coefficients.append(
                {
                    **common,
                    "term": term,
                    "estimate": float(estimates[term]),
                    "standard_error": float(standard_errors[term]),
                    "hac_t": float(tvalues[term]),
                    "ci95_low": float(bounds.loc[term, 0]),
                    "ci95_high": float(bounds.loc[term, 1]),
                    "units": "Monthly decimal return"
                    if term == "const"
                    else "Factor loading",
                }
            )
        summaries.append(
            {
                **common,
                "monthly_alpha": float(estimates["const"]),
                "annual_alpha_arithmetic": float(estimates["const"]) * 12,
                "annual_alpha_ci95_low": float(bounds.loc["const", 0]) * 12,
                "annual_alpha_ci95_high": float(bounds.loc["const", 1]) * 12,
                "hac_t_alpha": float(tvalues["const"]),
                "beta_market": float(estimates["mktrf"]),
                "beta_smb": float(estimates["smb"]),
                "beta_hml": float(estimates["hml"]),
                "beta_momentum": float(estimates["umd"]),
                "adjusted_r2": adjusted_r2,
            }
        )

    for strategy in net.columns:
        family, model = (
            strategy.rsplit("__", 1) if "__" in strategy else ("control", strategy)
        )
        fit_response(
            net[strategy] - rf[strategy],
            {
                "kind": "portfolio",
                "family": family,
                "model": model,
                "strategy": strategy,
                "candidate": strategy,
                "benchmark": "",
                "comparison": "",
            },
        )
    for family, benchmark, candidate, reference in comparisons:
        fit_response(
            net[candidate] - net[reference],
            {
                "kind": "active",
                "family": family,
                "model": "corrlib",
                "strategy": "",
                "candidate": candidate,
                "benchmark": reference,
                "comparison": f"{candidate} - {reference}",
            },
        )
    return {
        "factor_summary": pd.DataFrame(summaries),
        "factor_coefficients": pd.DataFrame(coefficients),
        "monthly_portfolio_returns": monthly,
    }


def _statistics(part):
    excess = part.net_return.to_numpy() - part.risk_free_return.to_numpy()
    sd = excess.std(ddof=1)
    return {
        "n_days": len(part),
        "n_months": part.date.dt.to_period("M").nunique(),
        "mean_daily_excess": float(excess.mean()),
        "annual_volatility": float(part.net_return.std(ddof=1) * np.sqrt(252)),
        "sharpe": float(excess.mean() / sd * np.sqrt(252)) if sd > 1e-12 else np.nan,
    }


def period_stability(
    daily: pd.DataFrame, *, benchmarks: tuple[str, ...] | None = None
) -> dict[str, pd.DataFrame]:
    """Report every calendar year, fixed periods, and leave-one-year-out statistics.

    The original ledgers/fees are never rerun or reset at year boundaries. The
    leave-one-year-out rows omit observations for one year and compute Sharpe,
    not an investable stitched NAV path or a new strategy backtest.
    """
    frame, monthly = _panel(daily)
    comparisons = _comparisons(frame.strategy.unique(), benchmarks)
    calendar, periods, exclusions, differences = [], [], [], []
    frame["year"] = frame.date.dt.year
    for (strategy, year), part in frame.groupby(["strategy", "year"], sort=True):
        calendar.append(
            {
                "strategy": strategy,
                "year": int(year),
                **_statistics(part),
                "net_return": float((1 + part.net_return).prod() - 1),
                "partial_year": part.date.dt.to_period("M").nunique() < 12,
            }
        )
    definitions = [
        ("full_sample", None, None),
        ("2020_2022", pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31")),
        ("2023_onward", pd.Timestamp("2023-01-01"), None),
    ]
    for name, start, end in definitions:
        subset = frame
        if start is not None:
            subset = subset.loc[subset.date >= start]
        if end is not None:
            subset = subset.loc[subset.date <= end]
        if subset.empty:
            continue
        for strategy, part in subset.groupby("strategy", sort=True):
            periods.append(
                {
                    "period": name,
                    "strategy": strategy,
                    "start_date": part.date.min(),
                    "end_date": part.date.max(),
                    **_statistics(part),
                    "net_return": float((1 + part.net_return).prod() - 1),
                    "original_ledger_preserved": True,
                }
            )
    for year in sorted(frame.year.unique()):
        subset = frame.loc[frame.year != year]
        if subset.empty:
            continue
        scores = {}
        for strategy, part in subset.groupby("strategy", sort=True):
            stats = _statistics(part)
            scores[strategy] = stats["sharpe"]
            exclusions.append(
                {
                    "excluded_year": int(year),
                    "strategy": strategy,
                    **stats,
                    "analysis_kind": "Omit observations only; no stitched investment path",
                }
            )
        for family, benchmark, candidate, reference in comparisons:
            differences.append(
                {
                    "excluded_year": int(year),
                    "family": family,
                    "benchmark": benchmark,
                    "candidate": candidate,
                    "reference": reference,
                    "sharpe_corrlib": scores[candidate],
                    "sharpe_benchmark": scores[reference],
                    "sharpe_difference": scores[candidate] - scores[reference],
                }
            )
    return {
        "calendar_year_stability": pd.DataFrame(calendar),
        "fixed_period_stability": pd.DataFrame(periods),
        "leave_one_year_out": pd.DataFrame(exclusions),
        "leave_one_year_out_comparisons": pd.DataFrame(differences),
        "monthly_return_validation": monthly,
    }


def block_length_sensitivity(
    daily: pd.DataFrame,
    *,
    block_lengths: tuple[int, ...] = (6, 12, 18),
    repetitions: int = 5000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Vary dependence blocks for the six original new-strategy comparisons only."""
    frame, _ = _panel(daily)
    if not block_lengths or len(set(block_lengths)) != len(block_lengths):
        raise ValueError("Use distinct nonempty block lengths.")
    results = []
    for block in block_lengths:
        if (
            not isinstance(block, (int, np.integer))
            or isinstance(block, bool)
            or block < 1
        ):
            raise ValueError("Block lengths must be positive integers.")
        comparisons = compare_universe_strategies(
            frame,
            block_months=int(block),
            repetitions=repetitions,
            seed=seed,
        )
        comparisons["is_original_primary_block"] = block == 12
        comparisons["block_grid_size"] = len(block_lengths)
        comparisons["interpretation"] = (
            "Descriptive dependence sensitivity; no winning block is selected"
        )
        results.append(comparisons)
    return pd.concat(results, ignore_index=True)


def run_research_robustness(
    daily: pd.DataFrame,
    factors: pd.DataFrame,
    *,
    benchmarks: tuple[str, ...] | None = None,
    hac_lags: int = 6,
    block_lengths: tuple[int, ...] = (6, 12, 18),
    bootstrap_repetitions: int = 5000,
    seed: int = 2026,
) -> dict[str, pd.DataFrame]:
    """Return all attribution/stability/dependence tables, without choosing a rule."""
    tables = four_factor_diagnostics(
        daily, factors, hac_lags=hac_lags, benchmarks=benchmarks
    )
    tables.update(period_stability(daily, benchmarks=benchmarks))
    tables["bootstrap_block_sensitivity"] = block_length_sensitivity(
        daily, block_lengths=block_lengths, repetitions=bootstrap_repetitions, seed=seed
    )
    return tables
