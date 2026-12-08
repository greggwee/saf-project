"""Native return units, strict selected-ID coverage and supplementary execution."""

import json

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.native_strategy import (
    NativeExtensionConfig,
    read_native_inputs,
    run_native_extension,
)
from saf.evaluation.strategy_study import EIGHT_TICKERS


@pytest.fixture
def native_files(tmp_path):
    folder = tmp_path / "crsp"
    folder.mkdir()
    dates = pd.bdate_range("2022-01-03", "2022-02-28")
    rows = pd.DataFrame({"dlycaldt": dates}).merge(
        pd.DataFrame({"permno": [10107, 14593, 99999]}), how="cross"
    )
    rows["dlyret"] = rows.permno.map({10107: 0.01, 14593: -0.02})
    # Unselected asset rows are deliberately invalid: Arrow ID filtering must
    # occur before completeness checks or materialization of the stock panel.
    rows.to_parquet(folder / "crsp_dsf_v2_2022.parquet", index=False)
    pd.DataFrame({"caldt": dates, "vwretd": 0.003}).to_parquet(
        folder / "crsp_dsp500_v2.parquet", index=False
    )
    ff = tmp_path / "ff.parquet"
    pd.DataFrame(
        {"date": ["2022-01-01", "2022-02-01"], "mktrf": [0.02, -0.03], "rf": [0.001, 0.002]}
    ).to_parquet(ff, index=False)
    return folder, ff


def test_native_inputs_use_total_returns_and_decimal_ff_without_rescaling(native_files):
    daily, index, market, sources = read_native_inputs(
        *native_files, ["10107", "14593"], start_month="2022-01", end_month="2022-02"
    )
    assert set(daily) == {"10107", "14593"}
    np.testing.assert_array_equal(daily["10107"], 0.01)
    np.testing.assert_array_equal(daily["14593"], -0.02)
    np.testing.assert_array_equal(index, 0.003)
    np.testing.assert_allclose(market.market_return, [0.021, -0.028])
    np.testing.assert_allclose(market.risk_free_return, [0.001, 0.002])
    assert len(sources) == 3


@pytest.mark.parametrize("kind", ["row", "return"])
def test_missing_native_observation_never_gets_filled(native_files, kind):
    path = native_files[0] / "crsp_dsf_v2_2022.parquet"
    frame = pd.read_parquet(path)
    if kind == "row":
        frame = frame.iloc[1:]
    else:
        frame.loc[0, "dlyret"] = np.nan
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="observed|Missing/invalid"):
        read_native_inputs(
            *native_files, ["10107", "14593"], start_month="2022-01", end_month="2022-02"
        )


def test_duplicate_native_security_session_raises(native_files):
    path = native_files[0] / "crsp_dsf_v2_2022.parquet"
    frame = pd.read_parquet(path)
    pd.concat([frame, frame.iloc[[0]]]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Duplicate selected"):
        read_native_inputs(
            *native_files, ["10107", "14593"], start_month="2022-01", end_month="2022-02"
        )


def test_native_index_calendar_and_monthly_rf_must_be_complete(native_files):
    ff = native_files[1]
    pd.read_parquet(ff).iloc[:1].to_parquet(ff, index=False)
    with pytest.raises(ValueError, match="omit required months"):
        read_native_inputs(
            *native_files, ["10107", "14593"], start_month="2022-01", end_month="2022-02"
        )


def test_native_supplement_preserves_forecasts_and_runs_separate_periods(tmp_path):
    tickers = [*EIGHT_TICKERS, *[f"OTHER{k}" for k in range(12)]]
    mapping = {ticker: str(10001 + k) for k, ticker in enumerate(tickers)}
    ids = np.array(sorted(map(int, mapping.values())))
    dates = pd.bdate_range("2021-01-01", "2026-06-30")
    rng = np.random.default_rng(512)
    common = rng.normal(0.0002, 0.008, len(dates))
    returns = common[:, None] + rng.normal(0, 0.005, (len(dates), len(ids)))
    daily = pd.DataFrame(returns, index=dates, columns=ids)
    folder = tmp_path / "crsp"
    folder.mkdir()
    for year, part in daily.groupby(daily.index.year):
        rows = part.rename_axis(index="dlycaldt", columns="permno").stack().rename("dlyret")
        rows.reset_index().to_parquet(folder / f"crsp_dsf_v2_{year}.parquet", index=False)
    pd.DataFrame({"caldt": dates, "vwretd": common}).to_parquet(
        folder / "crsp_dsp500_v2.parquet", index=False
    )
    ff = tmp_path / "ff.parquet"
    pd.DataFrame(
        {
            "date": pd.period_range("2021-01", "2026-06", freq="M").to_timestamp(),
            "mktrf": 0.02,
            "rf": 0.001,
        }
    ).to_parquet(ff, index=False)
    predictions = tmp_path / "predictions"
    i, j = np.triu_indices(len(ids), 1)
    originals = []
    for n, month in enumerate(pd.period_range("2015-01", "2026-06", freq="M")):
        frame = pd.DataFrame(
            {
                "month": (month - 1).to_timestamp(how="end").normalize(),
                "target_month": month.to_timestamp(how="end").normalize(),
                "i": ids[i],
                "j": ids[j],
                "corrlib": np.float32(0.3),
                "target": np.float32(0.3 + 0.05 * np.sin(n)),
            }
        )
        originals.append(frame)
    original = pd.concat(originals, ignore_index=True)
    for year, frame in original.groupby(original.target_month.dt.year):
        target = predictions / f"year={year}"
        target.mkdir(parents=True)
        frame.to_parquet(target / "part.parquet", index=False)
    output = tmp_path / "extension"
    protocol = tmp_path / "protocol.md"
    protocol.write_text("Frozen synthetic native-extension test protocol.\n")
    tables = run_native_extension(
        predictions,
        folder,
        ff,
        mapping,
        output,
        protocol=protocol,
        config=NativeExtensionConfig(lookbacks=(63,), costs_bps=(5,)),
    )
    summary = tables["summary"]
    assert set(summary.split) == {"source_check", "forward_2026"}
    assert set(summary.loc[summary.split == "source_check", "n_months"]) == {36}
    assert set(summary.loc[summary.split == "forward_2026", "n_months"]) == {6}
    assert "index_hold" in set(summary.strategy)
    assert not any("spy" in strategy.lower() for strategy in summary.strategy)
    assert set(summary.case) == {"20stocks_63days", "8stocks_63days"}
    assert len(summary) == 56  # 14 strategies x2 universes x2 separate periods.
    assert len(tables["risk_summary"]) == 12
    assert summary.loc[summary.split == "forward_2026", "descriptive_short_period"].all()
    source = pd.read_parquet(output / "inputs/selected_native_forecasts.parquet")
    paired = source.merge(original, on=["month", "target_month", "i", "j"], suffixes=("_a", "_b"))
    np.testing.assert_array_equal(paired.corrlib_a, paired.corrlib_b)
    np.testing.assert_array_equal(paired.target_a, paired.target_b)
    january = source.loc[source.target_month == "2026-01-31"]
    december = original.loc[original.target_month == "2025-12-31"]
    np.testing.assert_array_equal(january.persistence.to_numpy(), december.target.to_numpy())
    forward = pd.read_csv(output / "primary_daily_forward_2026.csv")
    first = forward.groupby("strategy", sort=False).first()
    np.testing.assert_allclose(first.gross_return, first.risk_free_return, atol=1e-12)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["primary_study_unchanged"]
    assert "not SPY" in manifest["market_benchmark"]
    assert "already decimal" in manifest["risk_free"]
    assert not (output / ".incomplete_native_extension").exists()
    with pytest.raises(FileExistsError):
        run_native_extension(predictions, folder, ff, mapping, output, protocol=protocol)
