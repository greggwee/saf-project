"""Verify the downstream suite against actual upstream artifact formats."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_config
from saf.evaluation.data import load_team_run
from saf.evaluation.suite import EvaluationConfig, run_evaluation


@pytest.fixture(scope="module")
def baseline_run(synthetic_dir, tmp_path_factory):
    from corrforecast.pipeline.run import run

    cfg = make_config(synthetic_dir, tmp_path_factory.mktemp("evaluation_adapter_runs"))
    run(cfg)
    return cfg


def test_team_artifacts_feed_all_four_tests(baseline_run, tmp_path):
    from corrforecast.data.loaders import load_inputs

    raw = load_inputs(baseline_run.data)
    # A synthetic traded proxy, in exactly the CSV contract required for real SPY.
    daily = raw.daily.pivot(index="date", columns="asset_id", values="ret").sort_index()
    prices = (100 * (1 + daily.mean(axis=1)).cumprod()).rename("adjusted_close")
    path = tmp_path / "spy.csv"
    prices.to_csv(path, index_label="date")
    inputs = load_team_run(baseline_run.run_dir, path, ["HAR", "LASSO"])
    expected_assets = set(daily.columns.astype(str))
    assert set(inputs.daily_returns.columns) == expected_assets
    assert set(inputs.forecasts.stock_i) | set(inputs.forecasts.stock_j) == expected_assets
    assert inputs.realized_covariances
    result = run_evaluation(
        inputs,
        tmp_path / "evaluation",
        EvaluationConfig(
            first_test_year=2005,
            min_train_months=12,
            benchmark="HAR",
            variance_lookback=60,
            bootstrap_repetitions=100,
        ),
    )
    assert set(result["accuracy_summary"].model) == {"HAR", "LASSO"}
    assert set(result["accuracy_summary"].n_months) == {12}
    assert set(result["market_summary"].n_months) == {12}
    assert set(result["gmv_summary"].n_months) == {12}
    np.testing.assert_allclose(
        result["gmv_targets"].groupby(["strategy", "target_month"]).weight.sum(), 1
    )


def test_external_forecasts_replace_model_columns(baseline_run, tmp_path):
    from corrforecast.data.loaders import load_inputs

    daily = load_inputs(baseline_run.data).daily
    dates = pd.DatetimeIndex(sorted(daily.date.unique()))
    path = tmp_path / "spy.csv"
    pd.DataFrame({"date": dates, "adjusted_close": np.linspace(100, 150, len(dates))}).to_csv(
        path, index=False
    )
    original = load_team_run(baseline_run.run_dir, path)
    supplied = original.forecasts.copy()
    supplied["model"] = supplied.model.map({"HAR": "historical", "LASSO": "our_method"})
    forecast_path = tmp_path / "supplied.csv"
    supplied.to_csv(forecast_path, index=False)
    replaced = load_team_run(baseline_run.run_dir, path, forecast_csv=forecast_path)
    assert set(replaced.forecasts.model) == {"historical", "our_method"}
    pd.testing.assert_frame_equal(replaced.forecasts, supplied.reset_index(drop=True))


def test_relative_team_input_paths_resolve_from_repo(baseline_run, tmp_path, monkeypatch):
    from corrforecast.config import dump_config
    from corrforecast.data.loaders import load_inputs

    repo = tmp_path / "team"
    (repo / "saf").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    target = repo / "artifacts" / "run"
    target.mkdir(parents=True)
    for name in ("features", "forecasts"):
        (target / name).symlink_to(baseline_run.run_dir / name, target_is_directory=True)
    relative = {
        name: Path(os.path.relpath(getattr(baseline_run.data, name), repo))
        for name in ("intraday", "daily", "monthly", "market")
    }
    cfg = baseline_run.model_copy(update={"data": baseline_run.data.model_copy(update=relative)})
    dump_config(cfg, target / "config.resolved.yaml")
    days = sorted(load_inputs(baseline_run.data).daily.date.unique())
    prices = tmp_path / "spy.csv"
    pd.DataFrame({"date": days, "adjusted_close": np.linspace(100, 150, len(days))}).to_csv(
        prices, index=False
    )
    monkeypatch.chdir(tmp_path)
    loaded = load_team_run(target, prices)
    assert set(loaded.forecasts.model) == {"HAR", "LASSO"}
