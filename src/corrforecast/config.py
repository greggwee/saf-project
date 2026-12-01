"""Typed configuration of the denoising step.

A denoising run is fully described by one YAML file parsed into :class:`DenoiseConfig`:
where the intraday prices are, which universe and dates to use, and which daily covariance
estimator to apply (see ``docs/denoising_spec.md``). Later pipeline stages extend this
model with their own sections, so that one YAML file can drive every stage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypeVar, overload

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    """Locations of the cleaned input data (see ``docs/data_contract.md``).

    The denoising step needs the intraday prices and the daily panel (trading calendar,
    universe and overnight returns).
    """

    intraday: Path = Field(
        description="Parquet file or (hive-partitioned) directory of intraday prices."
    )
    # Map contract column -> source column for the intraday files, e.g. the saf TAQ grid:
    # {asset_id: permno, timestamp: grid_time, price: mid}. Rows with a null price are dropped.
    intraday_columns: dict[str, str] = Field(default_factory=dict)
    daily: Path = Field(
        description="Parquet file with the daily stock panel (`ret_overnight`, trading calendar)."
    )
    universe: Path | None = Field(
        default=None,
        description="Optional CSV/Parquet with an `asset_id` column fixing the stock universe.",
    )
    start: str = "2000-01-01"
    end: str = "2020-12-31"
    session_open: str = "09:30"
    session_close: str = "16:00"
    universe_rule: Literal["balanced", "all"] = "balanced"
    # "balanced" keeps assets present on at least this share of trading days (1.0 = every day).
    balanced_min_coverage: float = Field(default=1.0, gt=0.0, le=1.0)


class EstimatorConfig(_Strict):
    """A daily (co)variance estimator from the registry in ``corrforecast.realized.estimators``."""

    name: str = "realized_cov"
    params: dict[str, Any] = Field(default_factory=dict)


class RealizedConfig(_Strict):
    estimator: EstimatorConfig = EstimatorConfig(name="realized_cov", params={"sampling": "15min"})
    # Estimator used for the negative semicovariances when the main estimator does
    # not produce them (neither denoising paper defines a semicovariance).
    semicov_estimator: EstimatorConfig = EstimatorConfig(
        name="realized_cov", params={"sampling": "15min"}
    )
    include_overnight: bool = True
    annualization: float = 252.0
    n_jobs: int = 1


class DenoiseConfig(_Strict):
    """One denoising run: intraday prices in, ``<output_dir>/<name>/daily/`` out."""

    name: str
    output_dir: Path = Path("artifacts")
    data: DataConfig
    realized: RealizedConfig = RealizedConfig()

    @field_validator("name")
    @classmethod
    def _safe_name(cls, v: str) -> str:
        if not v or any(c in v for c in r"\/:*?\"<>| "):
            raise ValueError("run name must be a non-empty filesystem-safe token")
        return v

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.name


C = TypeVar("C", bound=BaseModel)


@overload
def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> DenoiseConfig: ...


@overload
def load_config(path: str | Path, overrides: dict[str, Any] | None, schema: type[C]) -> C: ...


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
    schema: type[BaseModel] = DenoiseConfig,
) -> BaseModel:
    """Load a YAML config into ``schema``. Relative paths are relative to the working directory.

    A config may start with ``extends: <other.yaml>`` (resolved relative to the file); the
    parent is loaded first and this file is deep-merged on top, so variants only state
    what differs from their parent.  ``overrides`` is deep-merged last.
    """
    raw = _read_with_extends(Path(path))
    if overrides:
        raw = _deep_merge(raw, overrides)
    return schema.model_validate(raw)


def _read_with_extends(path: Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"circular `extends` chain: {[*_seen, path]}")
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(_read_with_extends(path.parent / parent, (*_seen, path)), raw)


def _deep_merge(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def dump_config(cfg: BaseModel, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, sort_keys=False)
