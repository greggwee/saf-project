"""Audit origin-known native forecast coverage without changing the universe.

This reports missing inputs; it never fills forecasts, drops names or inspects
future returns/realized correlations. Dates are timezone-naive session dates.
The caller supplies the intended point-in-time eligibility set, when available.
"""

from __future__ import annotations

from itertools import combinations
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.corrlib import file_digest, prediction_files
from saf.universe import is_excluded, load_segments


def _identifier(value) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Integral):
        return str(value)
    raise ValueError("Security IDs must be nonempty strings or integers.")


def audit_native_origin_coverage(
    prediction_month_frame: pd.DataFrame,
    daily: pd.DataFrame,
    eligibility_set: set[str] | set[int] | None = None,
    lookback: int = 63,
) -> dict:
    """Report one origin's pairs, historical-return coverage and PIT differences.

    Native frame requires month,i,j; optional target_month must be origin+1.
    Other columns (including realized target) are deliberately ignored. Daily
    returns use stable security IDs as columns, in decimal simple-return units.
    A valid history has exactly lookback past sessions, finite returns >= -1,
    and positive sample variance. No future availability screen is performed.
    """
    required = {"month", "i", "j"}
    frame = prediction_month_frame
    if not required <= set(frame) or frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Need nonempty native month,i,j records without missing dates or IDs.")
    if not isinstance(lookback, Integral) or lookback < 2:
        raise ValueError("Historical coverage needs an integer lookback of at least two sessions.")
    origin_values = pd.PeriodIndex(pd.to_datetime(frame.month), freq="M")
    if origin_values.hasnans or len(origin_values.unique()) != 1:
        raise ValueError("Audit exactly one observed forecast origin at a time.")
    origin = origin_values[0]
    if "target_month" in frame:
        targets = pd.PeriodIndex(pd.to_datetime(frame.target_month), freq="M")
        if targets.hasnans or not (targets == origin + 1).all():
            raise ValueError("Native target_month must be the month after the single origin.")
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.tz is not None
        or daily.index.hasnans
        or daily.index.has_duplicates
        or not daily.index.is_monotonic_increasing
    ):
        raise ValueError("Daily dates must be sorted, unique, observed and timezone-naive.")
    returns = daily.copy(deep=False)
    returns.columns = [_identifier(value) for value in daily.columns]
    if returns.columns.has_duplicates:
        raise ValueError("Historical return security IDs must remain unique after normalization.")
    left = frame.i.map(_identifier)
    right = frame.j.map(_identifier)
    names = sorted(set(left) | set(right))
    self_pairs = left == right
    pairs = {
        tuple(sorted((i, j)))
        for i, j in zip(left.loc[~self_pairs], right.loc[~self_pairs], strict=True)
    }
    expected_pairs = len(names) * (len(names) - 1) // 2
    missing_pair_ids = (
        [list(pair) for pair in combinations(names, 2) if pair not in pairs]
        if len(pairs) != expected_pairs
        else []
    )
    duplicate_pair_rows = int((~self_pairs).sum()) - len(pairs)
    past = returns.loc[returns.index.to_period("M") <= origin].tail(lookback)
    selected = past.reindex(columns=names).apply(pd.to_numeric, errors="coerce")
    good = (
        selected.notna().all()
        & np.isfinite(selected).all()
        & selected.ge(-1).all()
        & selected.var(ddof=1).gt(0)
    )
    if len(past) != lookback:
        good[:] = False
    missing_history = good.index[~good].tolist()
    eligibility = (
        {_identifier(value) for value in eligibility_set} if eligibility_set is not None else None
    )
    outside = sorted(set(names) - eligibility) if eligibility is not None else None
    absent = sorted(eligibility - set(names)) if eligibility is not None else None
    complete = (
        not missing_pair_ids
        and not missing_history
        and not duplicate_pair_rows
        and not self_pairs.any()
    )
    return {
        "asof_month": str(origin),
        "target_month": str(origin + 1),
        "n_names": len(names),
        "expected_pairs": expected_pairs,
        "observed_pairs": len(pairs),
        "missing_pairs": len(missing_pair_ids),
        "missing_pair_ids": missing_pair_ids,
        "duplicate_pair_rows": duplicate_pair_rows,
        "self_pair_rows": int(self_pairs.sum()),
        "lookback": int(lookback),
        "past_session_count": len(past),
        "past_returns_through": past.index[-1].date().isoformat() if len(past) else None,
        "missing_history_ids": missing_history,
        "eligibility_checked": eligibility is not None,
        "non_pit_names": outside,
        "missing_pit_names": absent,
        "complete_matrix_and_history": bool(complete),
        "complete_origin_coverage": bool(complete and not outside and not absent)
        if eligibility is not None
        else None,
    }


def _capitalization_coverage(frame: pd.DataFrame) -> dict:
    """Check optional origin caps, without filling or selecting stock names."""
    if not {"cap_i", "cap_j"} <= set(frame):
        return {"capitalizations_checked": False}
    caps = pd.concat(
        [
            frame[[side, f"cap_{side}"]].rename(columns={side: "stock", f"cap_{side}": "cap"})
            for side in ["i", "j"]
        ],
        ignore_index=True,
    )
    caps["stock"] = caps.stock.map(_identifier)
    caps["cap"] = pd.to_numeric(caps.cap, errors="coerce")
    conflicts = int(caps.groupby("stock").cap.nunique(dropna=False).gt(1).sum())
    invalid = int(caps.loc[~np.isfinite(caps.cap) | caps.cap.le(0), "stock"].nunique())
    values = caps.drop_duplicates("stock").cap
    valid = not conflicts and not invalid and np.isfinite(values.sum()) and values.sum() > 0
    weights = values / values.sum() if valid else None
    return {
        "capitalizations_checked": True,
        "cap_conflicts": conflicts,
        "invalid_capitalizations": invalid,
        "normalized_cap_weight_sum": float(weights.sum()) if valid else None,
        "largest_normalized_cap_weight": float(weights.max()) if valid else None,
    }


def audit_native_archives(
    predictions: Path,
    crsp_dir: Path,
    reference_ids: Path,
    *,
    start_target: str = "2015-01",
    end_target: str = "2022-12",
    lookback: int = 63,
) -> dict:
    """Stream native prediction chunks and audit each origin against PIT inputs.

    CRSP directory contains crsp_dsf_v2_YYYY.parquet and crsp_dsp500_v2.parquet.
    Read only daily date/ID/total returns with at least a year of warmup (or a
    larger calendar buffer for longer lookbacks), ending before the last target
    month. Each origin must occur in one native prediction file. Future return
    values and realized correlation targets are never read. No names are removed.
    """
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    if not isinstance(lookback, Integral) or lookback < 2:
        raise ValueError("Use an integer lookback of at least two sessions.")
    first, last = pd.Period(start_target, "M"), pd.Period(end_target, "M")
    if first > last:
        raise ValueError("The first target month must not follow the last target month.")
    crsp_dir, reference_ids = Path(crsp_dir), Path(reference_ids)
    history_start = first.start_time - pd.Timedelta(days=max(366, 3 * lookback))
    history_stop = last.start_time
    stock_files = [
        path
        for path in sorted(crsp_dir.glob("crsp_dsf_v2_*.parquet"))
        if path.stem[-4:].isdigit() and history_start.year <= int(path.stem[-4:]) <= (last - 1).year
    ]
    if not stock_files:
        raise FileNotFoundError("No annual CRSP daily-return files cover the requested origins.")
    calendar_path = crsp_dir / "crsp_dsp500_v2.parquet"
    if not calendar_path.is_file():
        raise FileNotFoundError(
            "Provide crsp_dsp500_v2.parquet for an independent session calendar."
        )
    calendar_frame = pd.read_parquet(calendar_path, columns=["caldt"])
    calendar = pd.DatetimeIndex(calendar_frame.caldt)
    if calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("The CRSP index session calendar must be unique, observed and sorted.")
    calendar = calendar[(calendar >= history_start) & (calendar < history_stop)]
    dataset = ds.dataset([str(path) for path in stock_files], format="parquet")
    raw = dataset.to_table(
        columns=["permno", "dlycaldt", "dlyret"],
        filter=(ds.field("dlycaldt") >= history_start.to_pydatetime())
        & (ds.field("dlycaldt") < history_stop.to_pydatetime()),
    ).to_pandas()
    if raw.empty or raw[["permno", "dlycaldt"]].isna().any().any():
        raise ValueError("CRSP stock dates and IDs must be nonempty and observed.")
    if raw.duplicated(["permno", "dlycaldt"]).any():
        raise ValueError("Duplicate CRSP security/session rows across supplied files.")
    daily = raw.pivot(index="dlycaldt", columns="permno", values="dlyret").reindex(calendar)
    segments = load_segments(reference_ids)
    excluded = is_excluded(segments)
    monthly, seen, used_predictions = [], set(), []
    for path in prediction_files(predictions):
        schema = pq.ParquetFile(path).schema_arrow
        columns = ["month", "target_month", "i", "j"] + [
            name for name in ["cap_i", "cap_j"] if name in schema.names
        ]
        frame = pq.read_table(
            path,
            columns=columns,
            filters=[
                ("target_month", ">=", first.start_time.to_pydatetime()),
                ("target_month", "<", (last + 1).start_time.to_pydatetime()),
            ],
        ).to_pandas()
        if frame.empty:
            continue
        used_predictions.append(path)
        for target, part in frame.groupby("target_month", sort=True):
            month = pd.Period(target, "M")
            if month in seen:
                raise ValueError(
                    "An origin appears in multiple prediction files; consolidate it first."
                )
            seen.add(month)
            origin = (month - 1).end_time.normalize()
            active = (
                (segments.valid_from <= origin)
                & (segments.valid_to >= origin)
                & (segments.member_from <= origin)
                & (segments.member_to >= origin)
            )
            eligible = set(segments.loc[active & ~excluded, "permno"])
            result = audit_native_origin_coverage(part, daily, eligible, lookback)
            result.update(
                n_raw_pit_names=int(segments.loc[active, "permno"].nunique()),
                n_eligible_pit_names=len(eligible),
                **_capitalization_coverage(part),
            )
            monthly.append(result)
    monthly.sort(key=lambda row: row["target_month"])
    expected = list(pd.period_range(first, last, freq="M"))
    summary = {
        "n_expected_origins": len(expected),
        "n_origins": len(monthly),
        "missing_target_months": [str(month) for month in expected if month not in seen],
        "forecast_names_min": min((row["n_names"] for row in monthly), default=None),
        "forecast_names_max": max((row["n_names"] for row in monthly), default=None),
        "complete_forecast_matrices": sum(
            row["missing_pairs"] == 0
            and row["duplicate_pair_rows"] == 0
            and row["self_pair_rows"] == 0
            for row in monthly
        ),
        "complete_historical_return_windows": sum(
            not row["missing_history_ids"] for row in monthly
        ),
        "complete_matrix_and_history": sum(row["complete_matrix_and_history"] for row in monthly),
        "exact_eligible_pit_universe": sum(
            not row["non_pit_names"] and not row["missing_pit_names"] for row in monthly
        ),
        "complete_origin_coverage": sum(row["complete_origin_coverage"] for row in monthly),
        "missing_pair_cells": sum(row["missing_pairs"] for row in monthly),
        "non_pit_name_months": sum(len(row["non_pit_names"]) for row in monthly),
        "missing_eligible_name_months": sum(len(row["missing_pit_names"]) for row in monthly),
    }
    return {
        "audit": "Native origin coverage; no strategy returns or forecast outcomes evaluated",
        "start_target": str(first),
        "end_target": str(last),
        "lookback": int(lookback),
        "history_read_start": history_start.date().isoformat(),
        "history_read_stop_exclusive": history_stop.date().isoformat(),
        "eligibility_definition": "Identifier and membership segments inclusive at origin calendar month end, with saf.universe.is_excluded shareclass exclusions; no future-outcome filtering",
        "capitalization_check": "Optional cap_i/cap_j must both be present; each monthly row records whether checked. Positive consistent caps are normalized only for a coverage diagnostic, not a portfolio allocation.",
        "limitations": "Coverage alone does not validate forecast values, upstream training or announced/effective membership timing. No incomplete months or assets are removed or repaired.",
        "summary": summary,
        "monthly_origin_coverage": monthly,
        "source_sha256": {
            str(path.resolve()): file_digest(path)
            for path in [*stock_files, calendar_path, reference_ids, *used_predictions]
        },
    }
