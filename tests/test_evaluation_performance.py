"""Verify net excess-return Sharpe, cash edge cases and strategy coverage."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.gmv import summarize_portfolios


def test_sharpe_uses_net_returns_matching_rf_and_sample_variance():
    # Net excess returns are 1%, -2%, 2%; mean=1/300, sample variance=13/30000.
    net = np.array([0.011, -0.018, 0.021])
    rf = np.array([0.001, 0.002, 0.001])
    daily = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-02", periods=3),
            "strategy": "model",
            "net_return": net,
            "gross_return": net + 0.005,
            "risk_free_return": rf,
            "turnover": 0.0,
        }
    )
    result = summarize_portfolios(daily).iloc[0]
    expected = np.sqrt(252) * (1 / 300) / np.sqrt(13 / 30000)
    assert result.sharpe == pytest.approx(expected)
    assert result.annual_volatility == pytest.approx(np.std(net, ddof=1) * np.sqrt(252))


def test_cash_sharpe_is_undefined_even_when_rf_changes():
    rf = np.array([0.001, 0.002, 0.0005])
    daily = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-02", periods=3),
            "strategy": "cash",
            "net_return": rf,
            "gross_return": rf,
            "risk_free_return": rf,
            "turnover": 0.0,
        }
    )
    result = summarize_portfolios(daily).iloc[0]
    assert np.isnan(result.sharpe)
    assert result.annual_volatility > 0  # RF can vary despite zero excess-return risk.


def test_every_model_benchmark_and_oracle_has_a_summary_row():
    names = [
        "our_method",
        "historical",
        "buy_and_hold",
        "historical_mean",
        "equal_weight",
        "oracle_correlation",
        "oracle_full_cov",
    ]
    daily = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": pd.bdate_range("2020-01-02", periods=3),
                    "strategy": name,
                    "net_return": [0.01, -0.02, 0.02],
                    "gross_return": [0.01, -0.02, 0.02],
                    "risk_free_return": 0.0,
                    "turnover": 0.0,
                }
            )
            for name in names
        ],
        ignore_index=True,
    )
    result = summarize_portfolios(daily).set_index("strategy")
    assert set(result.index) == set(names)
    assert np.isfinite(result.sharpe).all()
    assert result.loc["oracle_full_cov", "is_oracle"]
    assert not result.loc["our_method", "is_oracle"]
