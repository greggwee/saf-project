"""Native full-universe source contracts and realized-accounting safeguards."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.universe_data import (
    prepare_realized_accounting,
    read_native_universe,
)


def accounting_fixture():
    dates = pd.bdate_range("2020-01-02", periods=5)
    daily = pd.DataFrame(
        {
            "permno": [10001] * 5,
            "dlycaldt": dates,
            "dlyret": [0.0, 0.1, np.nan, -0.1, 0.02],
            "dlyretx": [0.0, 0.1, np.nan, -0.1, 0.02],
            "dlyprc": [100.0, 110.0, np.nan, 99.0, 100.98],
            "dlycumfacpr": [1.0] * 5,
        }
    )
    monthly = pd.DataFrame(
        {"permno": [10001], "mthcaldt": [dates[-1]], "mthret": [(1.1 * 0.9 * 1.02) - 1]}
    )
    return dates, daily, monthly


def test_verified_gap_bridge_is_realized_only_and_preserves_monthly_wealth():
    dates, rows, monthly = accounting_fixture()
    rows["dlyret"] = rows.dlyret.astype("Float64")
    raw, ledger, terminal, events, meta = prepare_realized_accounting(
        rows, monthly, pd.DataFrame(), dates
    )
    assert pd.isna(raw.loc[dates[2], "10001"])
    assert ledger.loc[dates[2], "10001"] == 0
    assert ledger.loc[dates[3], "10001"] == -0.1
    assert (1 + ledger["10001"]).prod() - 1 == pytest.approx(monthly.mthret.iloc[0])
    assert terminal.empty
    assert events.event.tolist() == ["verified_cumulative_return_bridge"]
    assert meta["verified_cumulative_return_bridge_cells"] == 1


@pytest.mark.parametrize(
    "failure", ["price", "monthly", "adjustment", "missing_metadata"]
)
def test_unproved_gap_remains_missing(failure):
    dates, rows, monthly = accounting_fixture()
    if failure == "price":
        rows.loc[3, "dlyprc"] = 101
    elif failure == "monthly":
        monthly.loc[0, "mthret"] = 0.2
    elif failure == "adjustment":
        rows.loc[3, "dlycumfacpr"] = 2
    else:
        rows = rows.drop(columns="dlycumfacpr")
    raw, ledger, _, events, meta = prepare_realized_accounting(
        rows, monthly, pd.DataFrame(), dates
    )
    assert pd.isna(raw.loc[dates[2], "10001"])
    assert pd.isna(ledger.loc[dates[2], "10001"])
    assert events.event.tolist() == ["unverified_internal_gap"]
    assert meta["verified_cumulative_return_bridge_cells"] == 0


def test_terminal_return_is_never_added_twice_and_tail_is_not_imputed():
    dates = pd.bdate_range("2020-01-02", periods=5)
    rows = pd.DataFrame(
        {"permno": [10001, 10001], "dlycaldt": dates[:2], "dlyret": [0.1, -0.2]}
    )
    monthly = pd.DataFrame(
        {"permno": [10001], "mthcaldt": [dates[1]], "mthret": [-0.12]}
    )
    delists = pd.DataFrame(
        {
            "permno": [10001],
            "delistingdt": [dates[0]],
            "deldlydt": [dates[1]],
            "delret": [-0.2],
            "delactiontype": ["MER"],
            "delpaymenttype": ["CASH"],
        }
    )
    raw, ledger, terminal, events, meta = prepare_realized_accounting(
        rows, monthly, delists, dates
    )
    assert terminal.to_dict() == {"10001": dates[1]}
    assert ledger.loc[dates[1], "10001"] == -0.2
    assert ledger.loc[dates[2] :, "10001"].isna().all()
    assert raw.equals(ledger)
    assert events.iloc[0].monthly_compounding_error == pytest.approx(0, abs=1e-12)
    assert meta["confirmed_terminal_events"] == 1
    delists.loc[0, "delret"] = -0.3
    _, _, terminal, events, _ = prepare_realized_accounting(
        rows, monthly, delists, dates
    )
    assert terminal.empty
    assert events.iloc[0].event == "unverified_delisting_record"


def test_duplicate_source_rows_fail_instead_of_aggregating():
    dates, rows, monthly = accounting_fixture()
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_realized_accounting(
            pd.concat([rows, rows.iloc[:1]]), monthly, pd.DataFrame(), dates
        )


def test_native_reader_keeps_ids_nans_and_decimal_factors(tmp_path):
    dates, rows, monthly = accounting_fixture()
    rows.to_parquet(tmp_path / "crsp_dsf_v2_2020.parquet", index=False)
    monthly.to_parquet(tmp_path / "crsp_msf_v2_2020.parquet", index=False)
    market = pd.DataFrame(
        {
            "caldt": dates,
            "vwretd": pd.array([0.01] * len(dates), dtype="Float64"),
            "sprtrn": pd.array([0.009] * len(dates), dtype="Float64"),
        }
    )
    market.to_parquet(tmp_path / "crsp_dsp500_v2.parquet", index=False)
    ff = pd.DataFrame({"date": [dates[-1]], "mktrf": [0.04], "rf": [0.001]})
    ff_path = tmp_path / "ff.parquet"
    ff.to_parquet(ff_path, index=False)
    data = read_native_universe(
        tmp_path, ff_path, str(dates[0].date()), str(dates[-1].date())
    )
    assert list(data.daily_returns.columns) == ["10001"]
    assert pd.isna(data.daily_returns.loc[dates[2], "10001"])
    assert data.ledger_daily_returns.loc[dates[2], "10001"] == 0
    assert data.monthly_factors.rf.iloc[0] == 0.001
    assert data.market_returns.market_return.iloc[0] == pytest.approx(1.01**5 - 1)
    assert data.market_returns.risk_free_return.iloc[0] == 0.001
    assert data.market_prices.iloc[-1] == pytest.approx(100 * 1.01**5)
    assert "not actual SPY" in data.metadata["market_proxy"]
