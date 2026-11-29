"""The pipeline on data in the layout of the team's ``data/`` folder (point-in-time S&P 500)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corrforecast.config import RunConfig
from corrforecast.data.adapters.saf_pull import TAQ_COLUMNS, prepare
from corrforecast.data.loaders import IntradayReader, load_inputs
from corrforecast.data.synthetic import SyntheticSpec
from corrforecast.features.panel import load_pairs
from corrforecast.models.rolling import load_predictions
from corrforecast.pipeline.run import run
from saf_format import write_saf_layout


@pytest.fixture(scope="module")
def saf_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("saf")
    info = write_saf_layout(
        root,
        SyntheticSpec(n_assets=20, start="2001-01-01", end="2005-12-31", steps_per_day=26, seed=11),
    )
    prepare(info["data"], info["taq"], root / "data" / "processed", info["segments"])
    return root, info


def _config(root: Path, out: Path, rule: str) -> RunConfig:
    p = root / "data" / "processed"
    return RunConfig.model_validate(
        {
            "name": f"saf_{rule}",
            "output_dir": str(out),
            "data": {
                "intraday": str(root / "data/taq/wrds_15min/with_overnight"),
                "intraday_columns": TAQ_COLUMNS,
                "daily": str(p / "daily.parquet"),
                "monthly": str(p / "monthly.parquet"),
                "market": str(p / "market.parquet"),
                "start": "2001-01-01",
                "end": "2005-12-31",
                "universe_rule": rule,
            },
            "features": {
                "exp_window": 60,
                "factor_characteristics": ["beta", "size", "bm", "rev", "mom"],
            },
            "models": {
                "train_years": 2,
                "val_years": 1,
                "first_test_year": 2004,
                "last_test_year": 2005,
            },
            "applications": {
                "pairs_n_partners": 4,
                "long_short_quantiles": 3,
                "long_short_characteristics": ["beta", "size", "bm", "mom"],
            },
        }
    )


def test_prepared_tables_follow_contract(saf_root) -> None:
    root, info = saf_root
    p = root / "data" / "processed"
    daily = pd.read_parquet(p / "daily.parquet")
    monthly = pd.read_parquet(p / "monthly.parquet")
    # daily rows exist only while a stock is an index member (membership applied by day)
    for a, frm in info["member_from"].items():
        assert daily.loc[daily["asset_id"] == a, "date"].min() >= frm
    for a, to in info["member_to"].items():
        if pd.notna(to):
            assert daily.loc[daily["asset_id"] == a, "date"].max() <= to
    assert daily["ret_overnight"].notna().mean() > 0.95
    assert {"beta", "size", "bm", "rev", "mom", "sector", "mktcap", "ret"} <= set(monthly.columns)
    assert monthly["sector"].ne("NA").all()
    assert monthly["beta"].notna().mean() > 0.3  # 24-month minimum window


def test_reader_maps_taq_columns(saf_root, tmp_path) -> None:
    root, _ = saf_root
    cfg = _config(root, tmp_path, "all")
    inputs = load_inputs(cfg.data, cfg.features.factor_characteristics)
    reader = IntradayReader.from_config(cfg.data, inputs.assets)
    d, frame = next(reader.iter_days(inputs.trading_days[:1]))
    assert list(frame.columns[:3]) == ["asset_id", "timestamp", "price"]
    assert frame["timestamp"].dt.tz is None
    assert frame["timestamp"].min() == d + pd.Timedelta("09:30:00")
    assert frame.groupby("asset_id").size().eq(27).all()  # 27 grid points per full day


@pytest.mark.parametrize("rule", ["balanced", "all"])
def test_pipeline_runs_on_saf_layout(saf_root, tmp_path, rule) -> None:
    root, info = saf_root
    cfg = _config(root, tmp_path, rule)
    run(cfg)
    n = 20 - 6 if rule == "balanced" else 20
    panel = load_pairs(cfg.run_dir / "features")
    assets_seen = np.union1d(panel["i"], panel["j"])
    assert len(assets_seen) == n
    assert panel.groupby("month").size().max() <= n * (n - 1) // 2
    preds = load_predictions(cfg.run_dir)
    assert preds[["HAR", "LASSO"]].notna().all().all()
    res = cfg.run_dir / "results"
    for f in ("r2_oos", "dm_ew", "pairs_summary", "risk_targeting", "gmv", "equity_premium"):
        assert (res / f"{f}.csv").exists(), f
    gmv = pd.read_csv(res / "gmv.csv")
    assert gmv["sd_ann_%"].notna().all()
    if rule == "all":
        # leavers and joiners are only paired while they are in the index
        sizes = panel.groupby("month").size()
        assert sizes.nunique() > 1
        leavers = [
            k for k, a in enumerate(sorted(info["member_to"])) if pd.notna(info["member_to"][a])
        ]
        t_leave = max(v for v in info["member_to"].values() if pd.notna(v))
        with_leaver = panel["i"].isin(leavers) | panel["j"].isin(leavers)
        assert with_leaver.any() and (panel.loc[with_leaver, "month"] <= t_leave).all()
        joiners = [
            k
            for k, a in enumerate(sorted(info["member_from"]))
            if info["member_from"][a] > min(info["member_from"].values())
        ]
        t_join = max(info["member_from"].values())
        with_joiner = panel["i"].isin(joiners) | panel["j"].isin(joiners)
        assert with_joiner.any() and (panel.loc[with_joiner, "month"] >= t_join).all()
