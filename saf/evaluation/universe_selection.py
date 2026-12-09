"""Describe supplied forecast-universe selection without changing that universe.

Only month/ID columns are read from prediction files. Optional subsequent
delisting dates provide retrospective diagnostic flags; neither these flags nor
membership differences are an investability screen or an input to allocation.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.corrlib import prediction_files
from saf.universe import is_excluded, load_segments


def compare_origin_membership(
    frame: pd.DataFrame,
    segments: pd.DataFrame,
    delistings: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Compare one native forecast origin with inclusive repository PIT segments.

    ``segments`` must be the normalized result of ``load_segments``. Return a
    compact monthly record and one row per missing/extra origin name. Same-month
    future delistings are explicitly retrospective descriptors, never evidence
    by themselves that a producer used future information.
    """
    if frame.empty or not {"month", "target_month", "i", "j"}.issubset(frame):
        raise ValueError("Use a nonempty native month/target_month/i/j frame.")
    origins = pd.PeriodIndex(frame.month, freq="M")
    targets = pd.PeriodIndex(frame.target_month, freq="M")
    if (
        origins.isna().any()
        or targets.isna().any()
        or origins.nunique() != 1
        or targets.nunique() != 1
    ):
        raise ValueError("Supply exactly one observed origin and target month.")
    origin, target = origins[0], targets[0]
    if target != origin + 1:
        raise ValueError("Target must immediately follow origin month.")
    ids = frame[["i", "j"]].to_numpy(dtype=float)
    if not np.isfinite(ids).all() or (ids <= 0).any() or (ids != np.floor(ids)).any():
        raise ValueError("Native PERMNOs must be positive observed integers.")
    ids = ids.astype(np.int64)
    names = set(ids.ravel())
    date = origin.end_time.normalize()
    active = (
        (segments.valid_from <= date)
        & (segments.valid_to >= date)
        & (segments.member_from <= date)
        & (segments.member_to >= date)
    )
    eligible_segments = segments.loc[active & ~is_excluded(segments)]
    eligible = set(eligible_segments.permno.astype(int))
    missing, extra = eligible - names, names - eligible
    nonself = ids[ids[:, 0] != ids[:, 1]]
    unique_pairs = np.unique(np.sort(nonself, axis=1), axis=0)
    expected = len(names) * (len(names) - 1) // 2
    event_rows = pd.DataFrame() if delistings is None else delistings
    details = []
    for stock in sorted(missing | extra):
        matching = eligible_segments.loc[eligible_segments.permno.eq(stock)]
        if matching.empty:
            matching = segments.loc[segments.permno.eq(stock)]
        row = matching.sort_values("valid_from").iloc[-1] if len(matching) else None
        end = row.member_to if row is not None else pd.NaT
        ticker = ""
        if row is not None:
            for column in ["crsp_tradingsymbol", "crsp_ticker", "ticker"]:
                if column in row and pd.notna(row[column]) and str(row[column]).strip():
                    ticker = str(row[column]).strip()
                    break
        next_events = pd.DataFrame()
        if not event_rows.empty:
            if not {"permno", "delistingdt"}.issubset(event_rows):
                raise ValueError("Optional delisting flags require permno,delistingdt.")
            next_events = event_rows.loc[
                event_rows.permno.eq(stock)
                & pd.to_datetime(event_rows.delistingdt).between(
                    target.start_time, target.end_time
                )
            ].sort_values("delistingdt")
        event = next_events.iloc[0] if len(next_events) else None
        details.append(
            {
                "asof_month": origin,
                "target_month": target,
                "stock": str(stock),
                "ticker": ticker,
                "difference": "origin_member_missing_from_forecast"
                if stock in missing
                else "forecast_name_not_origin_member",
                "membership_end": end,
                "membership_end_on_origin": bool(pd.notna(end) and end == date),
                "membership_ends_during_target": bool(
                    pd.notna(end) and date < end <= target.end_time
                ),
                "has_delisting_during_target": bool(len(next_events)),
                "target_delisting_date": event.delistingdt
                if event is not None
                else pd.NaT,
                "delactiontype": event.get("delactiontype")
                if event is not None
                else None,
                "delreasontype": event.get("delreasontype")
                if event is not None
                else None,
                "diagnostic_only": True,
            }
        )
    detail_frame = (
        pd.DataFrame(details)
        if details
        else pd.DataFrame(
            columns=[
                "asof_month",
                "target_month",
                "stock",
                "ticker",
                "difference",
                "membership_end",
                "membership_end_on_origin",
                "membership_ends_during_target",
                "has_delisting_during_target",
                "target_delisting_date",
                "delactiontype",
                "delreasontype",
                "diagnostic_only",
            ]
        )
    )
    record = {
        "asof_month": origin,
        "target_month": target,
        "forecast_names": len(names),
        "eligible_origin_names": len(eligible),
        "missing_origin_names": len(missing),
        "extra_origin_names": len(extra),
        "observed_unique_pairs": len(unique_pairs),
        "expected_pairs": expected,
        "missing_pair_cells": expected - len(unique_pairs),
        "duplicate_pair_rows": len(nonself) - len(unique_pairs),
        "self_pair_rows": int((ids[:, 0] == ids[:, 1]).sum()),
        "missing_names_leaving_during_target": int(
            (
                detail_frame.membership_ends_during_target
                & detail_frame.difference.eq("origin_member_missing_from_forecast")
            ).sum()
        )
        if len(detail_frame)
        else 0,
        "missing_names_with_target_delisting": int(
            (
                detail_frame.has_delisting_during_target
                & detail_frame.difference.eq("origin_member_missing_from_forecast")
            ).sum()
        )
        if len(detail_frame)
        else 0,
    }
    return record, detail_frame


def audit_forecast_selection(
    predictions: Path,
    reference_ids: Path,
    delistings_path: Path | None = None,
) -> dict:
    """Stream prediction ID columns and return monthly/exception tables plus summary.

    This describes upstream archive availability. It does not rewrite forecasts,
    add securities, repair targets, infer announcement timing, or certify causal
    selection. A missing origin member may reflect legitimate data requirements;
    only the producer can establish which requirements were knowable at origin.
    """
    reference_ids = Path(reference_ids)
    segments = load_segments(reference_ids)
    delistings = (
        pd.read_parquet(delistings_path) if delistings_path is not None else None
    )
    monthly, exceptions, seen = [], [], set()
    files = prediction_files(Path(predictions))
    for path in files:
        frame = pd.read_parquet(path, columns=["month", "target_month", "i", "j"])
        for target, part in frame.groupby("target_month", sort=True):
            month = pd.Period(target, freq="M")
            if month in seen:
                raise ValueError(
                    "Consolidate origins appearing in multiple native files."
                )
            seen.add(month)
            record, details = compare_origin_membership(part, segments, delistings)
            monthly.append(record)
            exceptions.append(details)
    if not monthly:
        raise ValueError("No native forecast months were found.")
    table = pd.DataFrame(monthly).sort_values("target_month").reset_index(drop=True)
    detail_records = [
        record for frame in exceptions for record in frame.to_dict("records")
    ]
    details = (
        pd.DataFrame.from_records(detail_records)
        if detail_records
        else exceptions[0].iloc[:0].copy()
    )
    if not details.empty:
        details = details.sort_values(["target_month", "stock"]).reset_index(drop=True)
    summary = {
        "n_months": len(table),
        "start_target": str(table.target_month.min()),
        "end_target": str(table.target_month.max()),
        "forecast_names_min": int(table.forecast_names.min()),
        "forecast_names_max": int(table.forecast_names.max()),
        "missing_origin_member_months": int(table.missing_origin_names.sum()),
        "extra_origin_member_months": int(table.extra_origin_names.sum()),
        "exact_origin_membership_months": int(
            ((table.missing_origin_names == 0) & (table.extra_origin_names == 0)).sum()
        ),
        "missing_pair_cells": int(table.missing_pair_cells.sum()),
        "missing_members_with_target_month_delisting": int(
            table.missing_names_with_target_delisting.sum()
        ),
        "reference_sha256": sha256(reference_ids.read_bytes()).hexdigest(),
        "delistings_sha256": sha256(Path(delistings_path).read_bytes()).hexdigest()
        if delistings_path is not None
        else None,
        "membership_definition": "Repository identifier and membership segments inclusive at origin calendar month-end, applying saf.universe.is_excluded share-class policy.",
        "evaluation_universe": "The supplied forecast pair IDs remain the evaluation universe. This audit never removes or adds an evaluation stock.",
        "interpretation": "Conditional archive availability: omissions and retrospective failure-month flags do not establish their cause. Upstream publication timing, availability screens and origin-known membership announcements require producer verification.",
        "retrospective_flags": "Subsequent membership ends and delisting events are descriptive only and never passed into any forecast, baseline, signal, or optimization universe.",
    }
    return {
        "universe_selection_monthly": table,
        "universe_selection_exceptions": details,
        "universe_selection_summary": summary,
    }
