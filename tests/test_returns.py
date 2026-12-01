import numpy as np
import pandas as pd
import pytest

from saf.grid import TZ, session_grid
from saf.returns import (OVERNIGHT_COL, attach_overnight, daily_open_close, load_price_factor_days,
                         overnight_returns)

D = [pd.Timestamp("2014-06-05"), pd.Timestamp("2014-06-06"), pd.Timestamp("2014-06-09")]


def _grid(permno, day, open_mid, close_mid):
    g = session_grid(day, "16:00:00")
    mid = np.full(len(g), np.nan)
    mid[0], mid[-1] = open_mid, close_mid
    return pd.DataFrame({"permno": permno, "date": day, "grid_time": g, "mid": mid})


@pytest.fixture
def panel():
    return pd.concat([_grid(1, D[0], 10, 11), _grid(1, D[1], 12, 13), _grid(1, D[2], 2, 2.1),
                      _grid(2, D[0], 50, 51), _grid(2, D[2], 52, 53)],     # 2 absent on D[1]
                     ignore_index=True)


def test_overnight(panel):
    on = overnight_returns(daily_open_close(panel)).set_index(["permno", "date"])[OVERNIGHT_COL]
    assert np.isnan(on[(1, D[0])])                                  # first session of the panel
    assert on[(1, D[1])] == pytest.approx(np.log(12 / 11))
    assert on[(1, D[2])] == pytest.approx(np.log(2 / 13))           # 7:1 split, unmasked here
    assert np.isnan(on[(2, D[2])])                                  # absent on the previous session


def test_factor_days_masked(panel):
    fac = pd.DataFrame({"permno": [1], "date": [D[2]]})
    on = overnight_returns(daily_open_close(panel), fac).set_index(["permno", "date"])[OVERNIGHT_COL]
    assert np.isnan(on[(1, D[2])]) and on[(1, D[1])] == pytest.approx(np.log(12 / 11))


def test_attach_overnight_on_open_row_only(panel):
    out = attach_overnight(panel, overnight_returns(daily_open_close(panel)))
    x = out[(out["permno"] == 1) & (out["date"] == D[1])]
    assert x[OVERNIGHT_COL].iloc[0] == pytest.approx(np.log(12 / 11))
    assert x[OVERNIGHT_COL].iloc[1:].isna().all()
    assert len(out) == len(panel)


def test_load_price_factor_days(tmp_path):
    pd.DataFrame({"permno": [1, 1, 2], "dlycaldt": ["2014-06-06", "2014-06-09", "2014-06-09"],
                  "dlyfacprc": [1.0, 7.0, np.nan]}).to_parquet(tmp_path / "crsp_dsf_v2_2014.parquet")
    f = load_price_factor_days(tmp_path)
    assert f.values.tolist() == [[1, pd.Timestamp("2014-06-09")]]
    assert load_price_factor_days(tmp_path / "none").empty


def test_missing_session_gives_nan(panel):
    # D[1] missing from the files: with the calendar, D[2] is not compared to D[0]'s close
    p = panel[panel["date"] != D[1]]
    on = overnight_returns(daily_open_close(p), sessions=D).set_index(["permno", "date"])[OVERNIGHT_COL]
    assert np.isnan(on[(1, D[2])]) and np.isnan(on[(2, D[2])])
    on2 = overnight_returns(daily_open_close(p)).set_index(["permno", "date"])[OVERNIGHT_COL]
    assert on2[(2, D[2])] == pytest.approx(np.log(52 / 51))          # without calendar: 2-day return
