"""Stored forecasts remain unchanged; explicit persistence has no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.corrlib import prediction_files
from saf.evaluation.data import simulate_inputs
from saf.evaluation.shared_run import (
    add_persistence_benchmark,
    prepare_shared_comparison,
    run_shared_comparison,
)


@pytest.fixture
def shared_files(tmp_path):
    inputs = simulate_inputs(n_stocks=5, n_months=84, first_target="2006-01", seed=71)
    mapping = {ticker: str(10001 + n) for n, ticker in enumerate(inputs.daily_returns)}
    frame = inputs.forecasts.loc[inputs.forecasts.model == "demo_smoothed"].merge(
        inputs.realized, on=["target_month", "stock_i", "stock_j"], validate="one_to_one"
    )
    frame = frame.rename(
        columns={
            "asof_month": "month",
            "stock_i": "i",
            "stock_j": "j",
            "correlation": "corrlib",
            "realized_correlation": "target",
        }
    ).drop(columns="model")
    for key in ["month", "target_month"]:
        frame[key] = frame[key].dt.to_timestamp(how="end").dt.normalize()
    for key in ["i", "j"]:
        frame[key] = frame[key].map(mapping).astype("int32")
        frame[f"cap_{key}"] = frame[key].astype(float) * 100
    archive = tmp_path / "native"
    for year, part in frame.groupby(frame.target_month.dt.year):
        folder = archive / "predictions" / f"year={year}"
        folder.mkdir(parents=True)
        part.to_parquet(folder / "part.parquet", index=False)
    prices = 100 * (1 + inputs.daily_returns).cumprod()
    stock_prices = tmp_path / "stock_prices.csv"
    prices.to_csv(stock_prices, index_label="date")
    spy_prices = tmp_path / "spy.csv"
    inputs.market_prices.to_csv(spy_prices, index_label="date")
    market = tmp_path / "market.csv"
    inputs.market_returns.to_csv(market, index=False)
    return {
        "predictions": archive,
        "stock_prices": stock_prices,
        "spy_prices": spy_prices,
        "market_returns": market,
        "stock_map": mapping,
        "first_target": "2006-01",
        "last_target": "2012-12",
    }


def _native(shared_files):
    return pd.concat([pd.read_parquet(p) for p in prediction_files(shared_files["predictions"])])


def test_persistence_uses_only_the_exact_prior_month(shared_files):
    frame = _native(shared_files)
    a = add_persistence_benchmark(frame)
    changed = frame.copy()
    changed.loc[changed.target_month >= "2010-01-01", "target"] = 0.95
    changed["corrlib"] *= 0.5
    b = add_persistence_benchmark(changed)
    known = a.target_month < "2010-02-01"
    np.testing.assert_array_equal(a.loc[known, "persistence"], b.loc[known, "persistence"])
    pd.testing.assert_frame_equal(
        a.drop(columns="persistence").reset_index(drop=True),
        frame.loc[frame.target_month > frame.target_month.min()]
        .sort_values(["target_month", "i", "j"])
        .reset_index(drop=True),
    )
    pair = a.loc[(a.i == 10001) & (a.j == 10002)]
    expected = frame.loc[(frame.i == 10001) & (frame.j == 10002)].sort_values("target_month")
    np.testing.assert_array_equal(pair.persistence, expected.target.iloc[:-1])


def test_missing_previous_pair_never_bridges_a_gap(shared_files):
    frame = _native(shared_files)
    missing = (frame.target_month == "2009-01-31") & (frame.i == 10001) & (frame.j == 10002)
    with pytest.raises(ValueError, match="previous-calendar-month"):
        add_persistence_benchmark(frame.loc[~missing])


def test_unknown_current_target_never_changes_same_month_persistence(shared_files):
    frame = _native(shared_files)
    baseline = add_persistence_benchmark(frame)
    last = frame.target_month.max()
    frame.loc[frame.target_month == last, "target"] = np.nan
    result = add_persistence_benchmark(frame)
    pd.testing.assert_frame_equal(result.drop(columns="target"), baseline.drop(columns="target"))
    assert result.loc[result.target_month == last, "target"].isna().all()
    # A missing PAST label cannot become a finite persistence forecast without
    # an explicitly supplied fallback; never drop the current eligible row.
    frame.loc[frame.target_month == frame.target_month.min(), "target"] = np.nan
    with pytest.raises(ValueError, match="previous-calendar-month"):
        add_persistence_benchmark(frame)


def test_origin_and_target_timing_is_enforced(shared_files):
    frame = _native(shared_files)
    frame["month"] = frame.target_month
    with pytest.raises(ValueError, match="calendar month after"):
        add_persistence_benchmark(frame)


def test_shared_input_preparation_rejects_incomplete_fixed_sample(shared_files, tmp_path):
    path = prediction_files(shared_files["predictions"])[1]
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="all pairs"):
        prepare_shared_comparison(**shared_files, destination=tmp_path / "incomplete")


def test_stored_forecasts_run_all_four_sections_and_real_report(shared_files, tmp_path):
    pytest.importorskip("reportlab")
    pypdf = pytest.importorskip("pypdf")
    output = tmp_path / "comparison"
    tables = run_shared_comparison(**shared_files, output_dir=output, first_test_year=2012)
    assert set(tables["accuracy_summary"].model) == {"corrlib", "persistence"}
    assert set(tables["gmv_summary"].n_months) == {12}
    assert set(tables["market_summary"].n_months) == {12}
    assert set(tables["premium_scores"].predictor) == {
        "corrlib_ew",
        "corrlib_vw",
        "persistence_ew",
        "persistence_vw",
    }
    derived = pd.concat([pd.read_parquet(p) for p in prediction_files(output / "comparison_run")])
    original = _native(shared_files)
    actual = derived.merge(original, on=["month", "target_month", "i", "j"], suffixes=("_a", "_b"))
    np.testing.assert_array_equal(actual.corrlib_a, actual.corrlib_b)
    np.testing.assert_array_equal(actual.target_a, actual.target_b)
    reader = pypdf.PdfReader(output / "comparison.pdf")
    assert len(reader.pages) == 6
    assert "PLACEHOLDER" not in reader.pages[0].extract_text()
    assert "not HAR" in reader.pages[0].extract_text()
    assert not (output / ".incomplete_export").exists()
    with pytest.raises(FileExistsError):
        prepare_shared_comparison(**shared_files, destination=output)
