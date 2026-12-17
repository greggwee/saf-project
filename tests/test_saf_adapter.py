"""The denoising step on data in the layout of the team's ``data/`` folder (point-in-time S&P 500)."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corrforecast.config import DenoiseConfig
from corrforecast.data.adapters.saf_pull import TAQ_COLUMNS, prepare
from corrforecast.data.loaders import IntradayReader, load_denoise_inputs
from corrforecast.data.synthetic import SyntheticSpec
from corrforecast.realized.compute import compute_daily_matrices
from tests.saf_format import write_saf_layout


@pytest.fixture(scope="module")
def saf_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("saf")
    info = write_saf_layout(
        root,
        SyntheticSpec(n_assets=20, start="2001-01-01", end="2005-12-31", steps_per_day=26, seed=11),
    )
    prepare(info["data"], info["taq"], root / "data" / "processed", info["segments"])
    return root, info


def _config(root: Path, out: Path, rule: str, **realized) -> DenoiseConfig:
    p = root / "data" / "processed"
    return DenoiseConfig.model_validate(
        {
            "name": f"saf_{rule}",
            "output_dir": str(out),
            "data": {
                "intraday": str(root / "data/taq/wrds_15min/with_overnight"),
                "intraday_columns": TAQ_COLUMNS,
                "daily": str(p / "daily.parquet"),
                "start": "2001-01-01",
                "end": "2002-12-31",
                "universe_rule": rule,
            },
            "realized": realized,
        }
    )


def test_prepared_tables_follow_contract(saf_root) -> None:
    root, info = saf_root
    p = root / "data" / "processed"
    daily = pd.read_parquet(p / "daily.parquet")
    # daily rows exist only while a stock is an index member (membership applied by day)
    for a, frm in info["member_from"].items():
        assert daily.loc[daily["asset_id"] == a, "date"].min() >= frm
    for a, to in info["member_to"].items():
        if pd.notna(to):
            assert daily.loc[daily["asset_id"] == a, "date"].max() <= to
    assert daily["ret_overnight"].notna().mean() > 0.95
    assert sorted(p.iterdir()) == [p / "daily.parquet", p / "universe.csv"]


def test_reader_maps_taq_columns(saf_root, tmp_path) -> None:
    root, _ = saf_root
    cfg = _config(root, tmp_path, "all")
    inputs = load_denoise_inputs(cfg.data)
    reader = IntradayReader.from_config(cfg.data, inputs.assets)
    d, frame = next(reader.iter_days(inputs.trading_days[:1]))
    assert list(frame.columns[:3]) == ["asset_id", "timestamp", "price"]
    assert frame["timestamp"].dt.tz is None
    assert frame["timestamp"].min() == d + pd.Timedelta("09:30:00")
    assert frame.groupby("asset_id").size().eq(27).all()  # 27 grid points per full day


@pytest.mark.parametrize("rule", ["balanced", "all"])
def test_denoise_runs_on_saf_layout(saf_root, tmp_path, rule) -> None:
    root, _ = saf_root
    cfg = _config(
        root, tmp_path, rule, estimator={"name": "bmn_factor", "params": {"n_factors": 2}}
    )
    store = compute_daily_matrices(cfg)
    dates, cov = store.load("cov")
    assert store.years() == [2001, 2002]
    # a stock is NaN exactly on the days it has no intraday data (outside index membership)
    daily = pd.read_parquet(root / "data" / "processed" / "daily.parquet")
    present = (
        daily.assign(v=True)
        .pivot(index="date", columns="asset_id", values="v")
        .reindex(index=dates, columns=store.assets)
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    diag = np.diagonal(cov, axis1=1, axis2=2)
    np.testing.assert_array_equal(np.isfinite(diag), present)
    if rule == "all":
        assert len(store.assets) == 20 and not present.all()
    else:
        assert present.all()


def test_inputs_from_the_intraday_files_match_the_daily_panel(saf_root, tmp_path) -> None:
    root, _ = saf_root
    cfg = _config(root, tmp_path, "all")
    raw = cfg.model_dump(mode="json")
    raw["data"].update(daily=None, overnight_column="ret_overnight_raw")
    from_files = load_denoise_inputs(DenoiseConfig.model_validate(raw).data)
    from_daily = load_denoise_inputs(cfg.data)
    assert from_files.source == "intraday:ret_overnight_raw" and from_daily.source == "daily"
    np.testing.assert_array_equal(from_files.assets, from_daily.assets)
    pd.testing.assert_index_equal(from_files.trading_days, from_daily.trading_days)
    a = from_daily.overnight
    b = from_files.overnight.reindex_like(a)
    both = (a.notna() & b.notna()).to_numpy()
    assert both.mean() > 0.7
    np.testing.assert_allclose(a.to_numpy()[both], b.to_numpy()[both], atol=0.01)
    # the files hold whole months around index entry and exit: never fewer stock-days
    assert from_files.overnight.notna().sum().sum() >= a.notna().sum().sum()


def test_non_parquet_files_next_to_the_data_are_ignored(saf_root, tmp_path) -> None:
    root, info = saf_root
    taq = tmp_path / "adjusted"  # adjust_overnight.py writes OVERNIGHT_REPORT.md here
    shutil.copytree(info["taq"], taq)
    (taq / "OVERNIGHT_REPORT.md").write_text("# report\n")
    raw = _config(root, tmp_path, "all").model_dump(mode="json")
    raw["data"].update(intraday=str(taq), daily=None, overnight_column="ret_overnight_raw")
    cfg = DenoiseConfig.model_validate(raw)
    inputs = load_denoise_inputs(cfg.data)
    reader = IntradayReader.from_config(cfg.data, inputs.assets)
    _, frame = next(reader.iter_days(inputs.trading_days[:1]))
    assert inputs.n_assets == 20 and len(frame) > 0


def test_overnight_source_is_required() -> None:
    with pytest.raises(ValueError, match="overnight"):
        DenoiseConfig.model_validate({"name": "x", "data": {"intraday": "a"}})
    cfg = DenoiseConfig.model_validate(
        {"name": "x", "data": {"intraday": "a"}, "realized": {"include_overnight": False}}
    )
    assert cfg.data.daily is None
