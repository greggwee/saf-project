"""Paired month-block uncertainty for strategy comparisons, not selection scores."""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_portfolio_interval(
    daily: pd.DataFrame,
    family: str,
    benchmark: str,
    block_months: int = 6,
    repetitions: int = 2000,
    seed: int = 2026,
    confidence_level: float = 0.95,
) -> dict:
    """Circularly resample paired calendar-month blocks and recompute daily stats.

    Corrlib and the benchmark share each resampled date, preserving cross-method
    dependence. Annual excess Sharpe uses sqrt(252); volatility uses raw daily
    net returns. ``confidence_level`` controls the two-sided percentile interval;
    its default preserves the original 95% output. Intervals are approximate,
    especially in short tests or when using extreme multiplicity-adjusted tails.
    """
    columns = {"date", "strategy", "net_return", "risk_free_return"}
    if not columns <= set(daily) or repetitions < 50 or block_months < 1:
        raise ValueError(
            "Need daily portfolio data, >=50 repetitions and a positive block."
        )
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError(
            "Confidence level must be finite and strictly between zero and one."
        )
    names = [f"{family}__corrlib", f"{family}__{benchmark}"]
    panels = []
    for name in names:
        part = daily.loc[daily.strategy == name].copy()
        part["date"] = pd.to_datetime(part.date)
        if part.empty or part.date.isna().any() or part.date.duplicated().any():
            raise ValueError("Strategy dates must be observed, nonempty and unique.")
        part = part.sort_values("date").set_index("date")
        if not np.isfinite(part[["net_return", "risk_free_return"]].to_numpy()).all():
            raise ValueError("Strategy returns and RF must be finite.")
        panels.append(part)
    a, b = panels
    if not a.index.equals(b.index):
        raise ValueError("Paired strategy calendars must match exactly.")
    if not np.allclose(a.risk_free_return, b.risk_free_return, rtol=0, atol=1e-14):
        raise ValueError("Paired strategies must use identical risk-free returns.")
    periods = a.index.to_period("M")
    months = sorted(periods.unique())
    if len(months) < 12 or len(months) < block_months:
        raise ValueError("At least 12 months and at least one full block are required.")
    if months != list(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Resampling requires consecutive months.")
    net = np.column_stack([a.net_return, b.net_return])
    excess = net - a.risk_free_return.to_numpy()[:, None]
    groups = [np.flatnonzero(periods == month) for month in months]

    def statistics(indices):
        x, r = excess[indices], net[indices]
        sd = x.std(axis=0, ddof=1)
        vol = r.std(axis=0, ddof=1)
        if (sd <= 1e-12).any() or (vol <= 1e-12).any():
            raise ValueError(
                "Nonzero return variation is required for paired statistics."
            )
        sharpes = x.mean(axis=0) / sd * np.sqrt(252)
        return sharpes[0] - sharpes[1], vol[0] / vol[1]

    actual = statistics(np.arange(len(a)))
    rng = np.random.default_rng(seed)
    draws = np.empty((repetitions, 2))
    for k in range(repetitions):
        starts = rng.integers(
            0, len(months), size=int(np.ceil(len(months) / block_months))
        )
        selected = np.concatenate(
            [(s + np.arange(block_months)) % len(months) for s in starts]
        )
        indices = np.concatenate([groups[int(m)] for m in selected[: len(months)]])
        draws[k] = statistics(indices)
    tail = (1 - confidence_level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail], axis=0)
    return {
        "family": family,
        "benchmark": benchmark,
        "block_months": block_months,
        "n_months": len(months),
        "repetitions": repetitions,
        "confidence_level": confidence_level,
        "sharpe_difference": actual[0],
        "sharpe_ci_low": low[0],
        "sharpe_ci_high": high[0],
        "volatility_ratio": actual[1],
        "vol_ratio_ci_low": low[1],
        "vol_ratio_ci_high": high[1],
    }
