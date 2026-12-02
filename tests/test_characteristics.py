import numpy as np
import pandas as pd
import pytest

from saf.characteristics import (OHLSON, RANKED, annual_vars, asof_by_gvkey, loadings, monthly_panel,
                                 quarterly_vars, rank_map)


def test_rank_map():
    x = pd.Series([3.0, np.nan, 1.0, 2.0, 2.0])
    r = rank_map(x)
    assert r.tolist() == [1.0, 0.0, -1.0, 0.0, 0.0]          # ties share the average rank
    assert rank_map(pd.Series([np.nan, 5.0])).tolist() == [0.0, 0.0]


def test_loadings_beta_median():
    c = pd.DataFrame({k: [1.0, 2.0, 3.0] for k in RANKED})
    c["beta"] = [0.5, np.nan, 1.5]
    L = loadings(c)
    assert L.shape == (3, 15) and L["beta_l"].tolist() == [0.5, 1.0, 1.5]


def _funda(rows):
    cols = ["at", "act", "che", "lct", "dlc", "dltt", "txp", "dp", "lt", "ceq", "pstk", "mib", "revt", "sale",
            "cogs", "ib", "ni", "pi", "ppegt", "invt", "capx", "csho", "ajex", "emp"]
    base = {c: 10.0 for c in cols}
    out = []
    for r in rows:
        d = dict(base, **r)
        out.append(d)
    df = pd.DataFrame(out)
    df["gvkey"] = "001"
    df["fyr"] = 12
    df["curcd"] = "USD"
    df["sich"] = 3674
    return df


def test_annual_vars_lags_and_timing():
    f = _funda([{"fyear": 2017, "datadate": pd.Timestamp("2017-12-31"), "at": 100.0, "ni": -1.0},
                {"fyear": 2018, "datadate": pd.Timestamp("2018-12-31"), "at": 110.0, "ni": -2.0},
                {"fyear": 2020, "datadate": pd.Timestamp("2020-12-31"), "at": 150.0, "ni": 1.0}])
    gnp = pd.DataFrame({"observation_date": pd.to_datetime(["2017-10-01", "2018-10-01", "2020-10-01"]),
                        "GNPDEF": [100.0, 100.0, 100.0]})
    a = annual_vars(f, gnp)
    assert a.loc[1, "agr"] == pytest.approx(0.1)
    assert np.isnan(a.loc[2, "agr"])                                    # 2019 missing: no lag
    assert a.loc[1, "avail"] == pd.Timestamp("2019-06-30")
    o = OHLSON
    exp = (o["const"] + o["size"] * np.log(110) + o["tlta"] * 10 / 110 + o["wcta"] * 0 + o["clca"] * 1
           + o["nita"] * -2 / 110 + o["futl"] * 20 / 10 + o["intwo"] * 1 + o["chin"] * (-1 / 3))
    assert a.loc[1, "oscore"] == pytest.approx(exp)
    g = pd.Series(["001"], index=pd.Index([7], name="permno"))
    row = asof_by_gvkey(a, g, "2019-06-28", 18).loc[7]
    assert row["datadate"] == pd.Timestamp("2017-12-31")                # 2018 not usable before 2019-06-30
    assert asof_by_gvkey(a, g, "2019-07-31", 18).loc[7, "datadate"] == pd.Timestamp("2018-12-31")


def test_quarterly_avail_fallback():
    q = pd.DataFrame({"gvkey": "001", "datadate": pd.to_datetime(["2019-03-31", "2019-06-30"]),
                      "rdq": [pd.Timestamp("2019-04-25"), pd.NaT], "ibq": [1.0, 2.0], "niq": 1.0, "atq": [50.0, 60.0],
                      "ltq": 1.0, "cheq": 1.0, "ceqq": 1.0})
    v = quarterly_vars(q)
    assert v.loc[1, "avail"] == pd.Timestamp("2019-10-30") and v.loc[1, "roa"] == pytest.approx(2 / 50)


def test_monthly_panel_beta_and_momentum():
    months = pd.period_range("2010-01", "2015-12", freq="M")
    rng = np.random.default_rng(0)
    mkt = rng.normal(0.01, 0.04, len(months))
    ret = 0.001 + 1.5 * mkt
    msf = pd.DataFrame({"permno": 1, "mthcaldt": months.to_timestamp(how="end").normalize(), "mthret": ret,
                        "mthprc": 10.0, "shrout": 100.0, "siccd": 3674})
    ff = pd.DataFrame({"date": months.to_timestamp(), "mktrf": mkt, "rf": 0.0})
    dsp = pd.DataFrame({"caldt": months.to_timestamp(how="end").normalize(), "sprtrn": mkt})
    p = monthly_panel(msf, ff, dsp)
    assert p["beta"][1].iloc[-1] == pytest.approx(1.5)
    assert np.isnan(p["beta"][1].iloc[22]) and np.isfinite(p["beta"][1].iloc[23])   # >= 24 months
    exp_mom = np.prod(1 + ret[-12:-1]) - 1
    assert p["mom"][1].iloc[-1] == pytest.approx(exp_mom)
    assert p["size"][1].iloc[-1] == pytest.approx(np.log(1000))
