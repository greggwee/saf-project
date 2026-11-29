"""Data contracts for every input the pipeline ingests.

The data team owns cleaning and engineering; this module owns the *interface*.
Each :class:`TableSchema` lists required and optional columns with a coarse
dtype kind and value checks.  :func:`validate` collects **all** violations and
raises a single :class:`DataContractError`, so problems can be fixed in one pass.

The human-readable version of these contracts lives in ``docs/data_contract.md``;
keep the two in sync.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class DataContractError(ValueError):
    """Raised when an input table violates its data contract."""


Kind = str  # one of "datetime", "numeric", "integer", "id", "string"


@dataclass(frozen=True)
class Column:
    name: str
    kind: Kind
    required: bool = True
    check: Callable[[pd.Series], pd.Series] | None = None  # returns boolean mask of *valid* rows
    check_doc: str = ""
    nullable: bool = False


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Column, ...]
    unique_key: tuple[str, ...] = ()
    doc: str = ""
    extra_allowed: bool = True
    _by_name: dict[str, Column] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_name", {c.name: c for c in self.columns})

    @property
    def required(self) -> list[str]:
        return [c.name for c in self.columns if c.required]

    def column(self, name: str) -> Column:
        return self._by_name[name]


def _positive(s: pd.Series) -> pd.Series:
    return s > 0


def _finite(s: pd.Series) -> pd.Series:
    return pd.Series(np.isfinite(s.to_numpy(dtype=float)), index=s.index)


ID = Column("asset_id", "id", check_doc="stable security identifier (e.g. CRSP PERMNO)")

INTRADAY = TableSchema(
    name="intraday",
    doc="Cleaned intraday price observations (ticks, quotes or bars), one row per asset per timestamp.",
    columns=(
        ID,
        Column(
            "timestamp",
            "datetime",
            check_doc="exchange-local wall-clock time (tz-naive) or tz-aware",
        ),
        Column(
            "price",
            "numeric",
            check=_positive,
            check_doc="> 0; midquote recommended (BLT use midquotes)",
        ),
        Column(
            "date",
            "datetime",
            required=False,
            check_doc="trading date; derived from timestamp if absent",
        ),
    ),
    unique_key=("asset_id", "timestamp"),
)

DAILY = TableSchema(
    name="daily",
    doc="Daily stock panel.",
    columns=(
        Column("date", "datetime"),
        ID,
        Column("ret", "numeric", check=_finite, check_doc="daily simple total return (CRSP RET)"),
        Column(
            "ret_overnight",
            "numeric",
            required=False,
            nullable=True,
            check_doc="log return from previous close to today's first intraday price, split/dividend adjusted",
        ),
        Column("mktcap", "numeric", required=False, check=_positive, nullable=True),
        Column("price", "numeric", required=False, nullable=True),
        Column("shrcd", "integer", required=False, nullable=True),
        Column("exchcd", "integer", required=False, nullable=True),
        Column("n_trades", "numeric", required=False, nullable=True),
    ),
    unique_key=("date", "asset_id"),
)

MONTHLY = TableSchema(
    name="monthly",
    doc="Monthly stock panel; `month` is the last calendar day (or last trading day) of the month.",
    columns=(
        Column("month", "datetime"),
        ID,
        Column("mktcap", "numeric", check=_positive, check_doc="market cap at month end"),
        Column("sector", "string", check_doc="GICS 2-digit sector code"),
        Column(
            "ret", "numeric", required=False, nullable=True, check_doc="monthly simple total return"
        ),
        # characteristic columns are checked dynamically against FeatureConfig.factor_characteristics
    ),
    unique_key=("month", "asset_id"),
)

MARKET = TableSchema(
    name="market",
    doc="Monthly market-level series used by the applications.",
    columns=(
        Column("month", "datetime"),
        Column("mkt_excess", "numeric", check_doc="CRSP VW market return minus risk-free rate"),
        Column("rf", "numeric", check_doc="one-month risk-free rate (simple, monthly)"),
    ),
    unique_key=("month",),
)


_KIND_CHECK: dict[str, Callable[[pd.Series], bool]] = {
    "datetime": lambda s: pd.api.types.is_datetime64_any_dtype(s),
    "numeric": lambda s: pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s),
    "integer": lambda s: pd.api.types.is_numeric_dtype(s),
    "id": lambda s: (
        pd.api.types.is_integer_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_object_dtype(s)
    ),
    "string": lambda s: (
        pd.api.types.is_string_dtype(s)
        or pd.api.types.is_object_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_integer_dtype(s)
    ),
}


def validate(
    df: pd.DataFrame, schema: TableSchema, extra_required: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Validate ``df`` against ``schema``; return it unchanged on success."""
    problems: list[str] = []
    for name in (*schema.required, *extra_required):
        if name not in df.columns:
            problems.append(f"missing required column {name!r}")
    for col in schema.columns:
        if col.name not in df.columns:
            continue
        s = df[col.name]
        if not _KIND_CHECK[col.kind](s):
            problems.append(f"column {col.name!r} has dtype {s.dtype}, expected {col.kind}")
            continue
        n_null = int(s.isna().sum())
        if n_null and not col.nullable:
            problems.append(f"column {col.name!r} has {n_null} null values")
        if col.check is not None:
            nn = s.dropna()
            bad = int((~col.check(nn)).sum())
            if bad:
                problems.append(f"column {col.name!r}: {bad} rows violate check ({col.check_doc})")
    for name in extra_required:
        if name in df.columns and not _KIND_CHECK["numeric"](df[name]):
            problems.append(f"column {name!r} must be numeric, got {df[name].dtype}")
    if schema.unique_key and all(k in df.columns for k in schema.unique_key):
        dup = int(df.duplicated(list(schema.unique_key)).sum())
        if dup:
            problems.append(f"{dup} duplicate rows on key {schema.unique_key}")
    if problems:
        raise DataContractError(
            f"[{schema.name}] data contract violated:\n  - " + "\n  - ".join(problems)
        )
    return df
