from pathlib import Path

import pytest
from pydantic import ValidationError

from corrforecast.config import DenoiseConfig, load_config
from corrforecast.realized.estimators import build_estimator

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "denoising"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_parse_and_build(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.name == path.stem
    for est in (cfg.realized.estimator, cfg.realized.semicov_estimator):
        build_estimator(est.name, est.params)  # unknown params raise


def test_extends_replaces_the_params_of_another_estimator(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "name: base\ndata: {intraday: a, daily: b}\n"
        "realized: {estimator: {name: realized_cov, params: {sampling: 15min}}, n_jobs: 3}\n"
    )
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\nname: child\n"
        "realized: {estimator: {name: qmle_afx, params: {psd: true}}}\n"
    )
    (tmp_path / "same.yaml").write_text(
        "extends: base.yaml\nname: same\n"
        "realized: {estimator: {name: realized_cov, params: {min_obs: 5}}}\n"
    )
    child = load_config(tmp_path / "child.yaml").realized
    assert child.estimator.params == {"psd": True} and child.n_jobs == 3
    same = load_config(tmp_path / "same.yaml").realized
    assert same.estimator.params == {"sampling": "15min", "min_obs": 5}


def test_defaults_match_paper() -> None:
    cfg = DenoiseConfig.model_validate({"name": "x", "data": {"intraday": "a", "daily": "b"}})
    assert cfg.realized.estimator.name == "realized_cov"
    assert cfg.realized.estimator.params["sampling"] == "15min"
    assert cfg.realized.semicov_estimator.params["sampling"] == "15min"
    assert cfg.realized.include_overnight
    assert cfg.realized.annualization == 252


def test_rejects_unknown_keys() -> None:
    base = {"name": "x", "data": {"intraday": "a", "daily": "b"}}
    with pytest.raises(ValidationError):
        DenoiseConfig.model_validate({**base, "typo_section": {}})
    with pytest.raises(ValidationError):
        DenoiseConfig.model_validate({**base, "realized": {"estimatr": {}}})
