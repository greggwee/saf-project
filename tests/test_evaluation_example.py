"""Verify causal placeholder forecasts and a complete example report."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.corrlib import prediction_files, read_stock_returns
from saf.evaluation.data import simulate_inputs
from saf.evaluation.demo import prepare_price_example, run_price_example


@pytest.fixture
def price_files(tmp_path):
    inputs = simulate_inputs(n_stocks=5, n_months=72, first_target="2006-01", seed=71)
    prices = 100 * (1 + inputs.daily_returns).cumprod()
    stocks = tmp_path / "prices.csv"
    prices.to_csv(stocks, index_label="date")
    proxy = tmp_path / "spy.csv"
    inputs.market_prices.to_csv(proxy, index_label="date")
    market = tmp_path / "market.csv"
    inputs.market_returns.to_csv(market, index=False)
    return {"stock_prices": stocks, "spy_prices": proxy, "market_returns": market}


def test_placeholder_forecasts_never_use_future_price_changes(price_files, tmp_path):
    before = prepare_price_example(
        **price_files, destination=tmp_path / "before", last_target="2011-12"
    )
    prices = pd.read_csv(price_files["stock_prices"], parse_dates=["date"])
    future = prices.date >= "2010-01-01"
    prices.loc[future, prices.columns[1]] *= np.linspace(1, 2, future.sum())
    prices.to_csv(price_files["stock_prices"], index=False)
    after = prepare_price_example(
        **price_files, destination=tmp_path / "after", last_target="2011-12"
    )
    a = pd.concat([pd.read_parquet(p) for p in prediction_files(before["run_dir"])])
    b = pd.concat([pd.read_parquet(p) for p in prediction_files(after["run_dir"])])
    known = a.target_month < "2010-02-01"
    np.testing.assert_allclose(
        a.loc[known, ["historical", "demo_smoothed"]],
        b.loc[known, ["historical", "demo_smoothed"]],
        atol=1e-12,
    )


def test_price_example_runs_all_sections_and_labels_pdf(price_files, tmp_path):
    pytest.importorskip("reportlab")
    pypdf = pytest.importorskip("pypdf")
    out = tmp_path / "example"
    tables = run_price_example(
        **price_files, output_dir=out, last_target="2011-12", first_test_year=2011
    )
    assert set(tables["gmv_summary"].n_months) == {12}
    reader = pypdf.PdfReader(out / "comparison.pdf")
    assert len(reader.pages) == 6
    assert "PLACEHOLDER FORECASTS" in reader.pages[0].extract_text()
    matrix = pd.read_csv(out / "matrix_example" / "historical_2011-01.csv", index_col=0)
    np.testing.assert_allclose(np.diag(matrix), 1)
    with pytest.raises(FileExistsError):
        prepare_price_example(**price_files, destination=out, last_target="2011-12")


def test_native_total_returns_keep_ids_and_missing_observations(tmp_path):
    path = tmp_path / "crsp.parquet"
    pd.DataFrame(
        {
            "dlycaldt": ["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03"],
            "permno": [10107, 14593, 10107, 14593],
            "dlyret": [0.01, -0.02, np.nan, -1.0],
        }
    ).to_parquet(path)
    daily = read_stock_returns(path, {"10107", "14593"})
    assert set(daily) == {"10107", "14593"}
    assert np.isnan(daily.loc["2020-01-03", "10107"])
    assert daily.loc["2020-01-03", "14593"] == -1.0
