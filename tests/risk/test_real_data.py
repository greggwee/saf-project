"""saf.risk.real_data and analysis/run_risk_book.py on tiny files in the team-Drive layout."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.risk.real_data import (align_inputs, correlation_by_month, fixed_universe, forecast_models,
                                forecast_provider, load_crsp_daily, load_ff_daily, load_forecasts)
from saf.risk.synthetic import make_market

N, PERMNO0 = 15, 10001


def _write_layout(root: Path, drop_permno_in=None):
    """data/{crsp,ff,forecasts_har_blt_leg2} with 2014-2015 daily data and 2015 forecasts."""
    m = make_market(N, 520, n_factors=2, seed=1, start="2014-01-02")
    permnos = np.arange(PERMNO0, PERMNO0 + N)
    (root / "crsp").mkdir(parents=True)
    (root / "ff").mkdir()
    long = pd.DataFrame(m.returns, index=m.dates, columns=permnos).stack().rename("dlyret").reset_index()
    long.columns = ["dlycaldt", "permno", "dlyret"]
    for y, g in long.groupby(long["dlycaldt"].dt.year):
        g.to_parquet(root / "crsp" / f"crsp_dsf_v2_{y}.parquet")
    pd.DataFrame({"date": m.dates, "mktrf": m.factors[:, 0], "smb": m.factors[:, 1],
                  "hml": 0.0, "umd": 0.0, "rf": 1e-5}).to_parquet(root / "ff" / "ff_factors_daily.parquet")
    iu, ju = np.triu_indices(N, 1)
    rows = []
    for tm in pd.period_range("2015-01", "2015-12", freq="M"):
        c = m.true_correlation(0)
        keep = np.ones(len(iu), bool)
        if drop_permno_in == str(tm):
            keep = (iu != 0) & (ju != 0)  # permno 10001 leaves the universe that month
        rows.append(pd.DataFrame({
            "month": (tm - 1).end_time.normalize(), "target_month": tm.end_time.normalize(),
            "i": permnos[iu[keep]].astype(np.int32), "j": permnos[ju[keep]].astype(np.int32),
            "target": c[iu, ju][keep].astype(np.float32), "has_target": True, "window": 0,
            "har": (0.9 * c[iu, ju][keep]).astype(np.float32), "blt": c[iu, ju][keep].astype(np.float32)}))
    fc = pd.concat(rows, ignore_index=True)
    for half, g in fc.groupby(pd.to_datetime(fc["target_month"]).dt.month <= 6):
        d = root / "forecasts_har_blt_leg2" / "year=2015"
        d.mkdir(parents=True, exist_ok=True)
        g.to_parquet(d / f"part-2015-{'01' if half else '07'}.parquet")
    return m, permnos


def test_loaders_and_universe(tmp_path):
    m, permnos = _write_layout(tmp_path, drop_permno_in="2015-03")
    root = tmp_path / "forecasts_har_blt_leg2"
    assert forecast_models(root) == ["har", "blt"]
    fc = load_forecasts(root, ["har", "blt"], "2015-02", "2015-11")
    assert fc["target_month"].min() == pd.Period("2015-02", "M") and set(fc.columns) == {
        "target_month", "i", "j", "har", "blt", "realized"}
    r = load_crsp_daily(tmp_path / "crsp", "2014-01-01", "2015-12-31")
    assert r.shape == (520, N) and np.allclose(r.to_numpy(), m.returns)
    ff = load_ff_daily(tmp_path / "ff" / "ff_factors_daily.parquet")
    assets = fixed_universe(fc, r)
    assert PERMNO0 not in assets and len(assets) == N - 1  # left the universe in 2015-03
    mats = correlation_by_month(fc, assets, "har")
    assert len(mats) == 10 and all(np.allclose(np.diag(c), 1) for c in mats.values())
    prov, repaired = forecast_provider(fc, assets, "blt")
    assert repaired == 0
    assert prov(pd.Timestamp("2015-04-15"), None).shape == (N - 1, N - 1)
    dates, excess, factors = align_inputs(r, ff, assets)
    assert excess.shape == (520, N - 1) and factors.shape == (520, 4)
    assert np.allclose(excess[:, 0], m.returns[:, 1] - 1e-5)


def test_run_risk_book_end_to_end(tmp_path, monkeypatch):
    _write_layout(tmp_path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
    import run_risk_book

    out = tmp_path / "out"
    rc = run_risk_book.main(["--data", str(tmp_path), "--warmup", "252", "--start", "2015-02",
                             "--end", "2015-06", "--run", "t", "--out", str(out)])
    assert rc == 0
    s = json.loads((out / "t" / "summary.json").read_text())
    assert s["model"] == "har" and s["n_assets"] == N and s["max_abs_net_exposure"] < 1e-9
    race = pd.read_csv(out / "t" / "horse_race.csv", index_col=0)
    assert {"corrlib_har", "corrlib_blt", "realized_hindsight", "raw_daily"} <= set(race.index)
