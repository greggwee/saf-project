from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from corrforecast.config import DenoiseConfig
from corrforecast.data.synthetic import SyntheticSpec, write_synthetic


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    write_synthetic(
        out,
        SyntheticSpec(n_assets=20, start="2001-01-01", end="2005-12-31", steps_per_day=26, seed=7),
    )
    return out


def make_config(data_dir: Path, out_dir: Path, **overrides) -> DenoiseConfig:
    """A denoising run on the synthetic data in ``data_dir`` (15-min baseline by default)."""
    raw = {
        "name": "test",
        "output_dir": str(out_dir),
        "data": {
            "intraday": str(data_dir / "intraday"),
            "daily": str(data_dir / "daily.parquet"),
            "start": "2001-01-01",
            "end": "2005-12-31",
        },
    }
    for k, v in overrides.items():
        raw[k] = {**raw.get(k, {}), **v} if isinstance(v, dict) else v
    return DenoiseConfig.model_validate(raw)
