from pathlib import Path

import pytest
from pydantic import ValidationError

from corrforecast.config import DenoiseConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "denoising"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_parse(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.name == path.stem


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
