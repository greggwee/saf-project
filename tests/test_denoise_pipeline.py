"""The denoising step end to end on synthetic data that satisfies the data contract."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from corrforecast.pipeline.cli import main
from corrforecast.realized.compute import compute_daily_matrices
from corrforecast.realized.psd import cov_to_corr
from corrforecast.realized.store import DailyMatrixStore
from tests.conftest import make_config


@pytest.fixture(scope="module")
def baseline_store(synthetic_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    cfg = make_config(synthetic_dir, tmp_path_factory.mktemp("runs"))
    return compute_daily_matrices(cfg)


def test_daily_store_matches_direct_computation(baseline_store, synthetic_dir: Path) -> None:
    store = baseline_store
    dates, cov = store.load("cov")
    _, semi = store.load("semicov")
    assert cov.shape[1:] == (20, 20) and len(dates) == len(store.dates())
    # recompute day 10 by hand: 15-min grid (26 returns) + overnight, annualised
    intr = pd.read_parquet(synthetic_dir / "intraday")
    daily = pd.read_parquet(synthetic_dir / "daily.parquet")
    d = dates[10]
    px = intr[intr["timestamp"].dt.normalize() == d].pivot(
        index="timestamp", columns="asset_id", values="price"
    )
    r = np.diff(np.log(px.to_numpy()), axis=0)
    assert r.shape[0] == 26
    on = (
        daily[daily["date"] == d]
        .set_index("asset_id")["ret_overnight"]
        .reindex(px.columns)
        .to_numpy()
    )
    expected = 252 * (r.T @ r + np.outer(on, on))
    np.testing.assert_allclose(cov[10], expected, rtol=1e-4)
    rn, onn = np.minimum(r, 0), np.minimum(on, 0)
    np.testing.assert_allclose(
        semi[10], 252 * (rn.T @ rn + np.outer(onn, onn)), rtol=1e-4, atol=1e-10
    )


def test_store_matrices_are_valid_covariances(baseline_store) -> None:
    _, cov = baseline_store.load("cov")
    assert np.isfinite(cov).all()
    np.testing.assert_allclose(cov, np.swapaxes(cov, 1, 2))
    assert (np.diagonal(cov, axis1=1, axis2=2) > 0).all()
    corr = cov_to_corr(cov, clip=False)
    assert np.nanmax(np.abs(corr)) <= 1 + 1e-5


def test_cli_denoise_writes_run(synthetic_dir: Path, tmp_path: Path) -> None:
    cfg = {
        "name": "cli_run",
        "output_dir": str(tmp_path / "artifacts"),
        "data": {
            "intraday": str(synthetic_dir / "intraday"),
            "daily": str(synthetic_dir / "daily.parquet"),
            "start": "2001-01-01",
            "end": "2001-12-31",
        },
        "realized": {"estimator": {"name": "bmn_factor", "params": {"n_factors": 2}}},
    }
    path = tmp_path / "cli_run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["denoise", str(path), "--n-jobs", "2"]) == 0
    run_dir = tmp_path / "artifacts" / "cli_run"
    assert "n_jobs: 2" in (run_dir / "config.resolved.yaml").read_text()
    store = DailyMatrixStore(run_dir / "daily")
    assert store.years() == [2001]
    _, cov = store.load("cov")
    # BMN is PSD and the overnight term is PSD (up to float32 storage rounding)
    eig = np.linalg.eigvalsh(cov.astype(float))
    assert (eig.min(axis=1) > -1e-6 * eig.max(axis=1)).all()


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("realized_cov", {"n_returns", "granularity_s"}),
        (
            "qmle_afx",
            {"n_returns", "granularity_s", "noise_var", "noise_share", "at_boundary", "psd"},
        ),
        ("bmn_factor", {"n_returns", "granularity_s", "n_factors", "k_n"}),
    ],
)
def test_diagnostics_file(synthetic_dir: Path, tmp_path: Path, name: str, fields: set) -> None:
    cfg = make_config(
        synthetic_dir,
        tmp_path,
        data={"end": "2001-02-28"},
        realized={"estimator": {"name": name, "params": {}}},
    )
    store = compute_daily_matrices(cfg)
    diag = store.load_diagnostics()
    assert set(diag.columns) == {"date", "asset_id"} | fields
    assert len(diag) == len(store.dates()) * len(store.assets)  # synthetic: every asset every day
    assert diag.set_index(["date", "asset_id"]).index.is_unique
    assert (diag["granularity_s"] == 900).all() and (diag["n_returns"] == 26).all()
    meta = json.loads((store.root / "meta.json").read_text())
    assert meta["estimator"]["name"] == name and "git_rev" in meta


def test_stocks_without_usable_data_are_nan(rng) -> None:
    from corrforecast.realized.compute import _DayJob, _estimate_day
    from corrforecast.realized.estimators import build_estimator
    from corrforecast.realized.sampling import DayObservations

    day = pd.Timestamp("2020-01-02")
    ts = pd.date_range(day + pd.Timedelta("09:30:00"), day + pd.Timedelta("16:00:00"), freq="15min")
    walk = np.exp(np.cumsum(rng.normal(0, 1e-3, (len(ts), 3)), axis=0))
    fr = pd.concat(
        [pd.DataFrame({"asset_id": a, "timestamp": ts, "price": walk[:, a]}) for a in range(3)]
        + [
            pd.DataFrame({"asset_id": 3, "timestamp": ts[-1:], "price": [3000.0]}),  # one price
            pd.DataFrame({"asset_id": 4, "timestamp": ts, "price": 50.0}),  # constant all day
        ]
    )
    obs = DayObservations.from_frame(day, fr, np.arange(5))
    job = _DayJob(obs, np.array([0.01, -0.02, 0.0, np.nan, np.nan]))
    rc = build_estimator("realized_cov", {})
    cov, semi, _ = _estimate_day(rc, None, job, 252.0, True)
    for m in (cov, semi):
        assert np.isnan(m[3:]).all() and np.isnan(m[:, 3:]).all()
        assert np.isfinite(m[:3, :3]).all()
    assert (np.diag(cov)[:3] > 0).all()
