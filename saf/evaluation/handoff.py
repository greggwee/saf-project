"""Export already-saved corrlib forecasts for a small downstream handoff.

Run in the producing model environment against its own trusted window pickles.
Only stored test forecasts are read; no model fitting or prediction is performed.
One window is loaded at a time, bounding memory by a single saved result.
"""

from __future__ import annotations

import gc
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from saf.evaluation.corrlib import file_digest
from saf.evaluation.labels import nullable_correlation_labels


def export_saved_forecasts(
    model_inputs: Path,
    source_run: Path,
    destination: Path,
    assets: list[int],
    models: list[str] | None = None,
) -> dict:
    """Write native wide pair archives for an explicitly prespecified ID subset.

    model_inputs/features/pairs supplies realized target and optional origin caps.
    source_run/window_NNN.pkl supplies test_pred, test_har and optional family_preds.
    Security IDs are PERMNOs, not array offsets. Missing model rows are rejected.
    Nullable outcomes remain present with ``has_target`` metadata. Saved fits
    must match the exact frozen model-input/source fingerprint: re-exporting
    legacy fits cannot repair previously omitted origin rows. The output does
    not certify publication timing or infer eligibility from future outcomes.
    """
    models = ["corrlib", "HAR"] if models is None else models
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError("Request at least two distinct stored model columns.")
    ids = sorted(set(map(int, assets)))
    if len(ids) < 2 or len(ids) != len(assets):
        raise ValueError("Supply at least two unique prespecified security IDs.")
    source_run, destination = Path(source_run).resolve(), Path(destination).resolve()
    if destination == source_run or source_run in destination.parents:
        raise ValueError("Export to a separate folder, outside the original model run.")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Use an empty handoff destination; original exports are preserved.")
    windows = sorted(source_run.glob("window_*.pkl"))
    if not windows:
        raise FileNotFoundError(
            "No saved window_*.pkl files. Summary CSVs alone cannot recover forecasts."
        )
    # This operation runs inside the producing model environment; regular
    # archive readers do not import model classes or load trusted pickles.
    from saf.corrlib.inputs.provenance import (
        input_fingerprint,
        require_origin_coverage,
        require_saved_input_match,
    )

    require_origin_coverage(model_inputs)
    fingerprint = input_fingerprint(model_inputs)
    labels = ds.dataset(
        str(Path(model_inputs) / "features" / "pairs"), format="parquet", partitioning="hive"
    )
    columns = ["month", "i", "j", "target"]
    if not set(columns) <= set(labels.schema.names):
        raise ValueError("Model inputs need month,i,j,target in features/pairs.")
    columns += [c for c in ["cap_i", "cap_j"] if c in labels.schema.names]
    destination.mkdir(parents=True, exist_ok=True)
    pending = destination / ".incomplete_export"
    pending.write_text("Export not complete. Do not evaluate these partitions yet.\n")
    files, sources, seen, count, n_unlabeled = [], [], set(), 0, 0
    for path in windows:
        # Trusted producer-owned pickles only, in that run's matching code environment.
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        require_saved_input_match(saved, fingerprint, context=path.name)
        result = saved["result"]
        available = {
            "corrlib": result.test_pred,
            "HAR": result.test_har,
            **getattr(result, "family_preds", {}),
        }
        missing = set(models) - set(available)
        if missing:
            raise ValueError(f"Window {result.window} has no stored models {sorted(missing)}.")
        reference = available[models[0]].index
        if not isinstance(reference, pd.MultiIndex) or list(reference.names) != ["t", "i", "j"]:
            raise ValueError("Stored forecasts need the native (t,i,j) index.")
        subset = reference.get_level_values("i").isin(ids) & reference.get_level_values("j").isin(
            ids
        )
        index = reference[subset]
        if index.empty:
            del saved, result, available
            gc.collect()
            continue
        origins = pd.DatetimeIndex(index.get_level_values("t"))
        target_months = origins.to_period("M") + 1
        if seen.intersection(target_months.unique()):
            raise ValueError("Saved test windows overlap; do not merge duplicate OOS forecasts.")
        seen.update(target_months.unique())
        frame = pd.DataFrame(
            {"month": origins, "i": index.get_level_values("i"), "j": index.get_level_values("j")}
        )
        predicate = (
            (ds.field("month") >= origins.min().to_pydatetime())
            & (ds.field("month") <= origins.max().to_pydatetime())
            & ds.field("i").isin(ids)
            & ds.field("j").isin(ids)
        )
        truth = labels.to_table(columns=columns, filter=predicate).to_pandas()
        truth["month"] = pd.to_datetime(truth.month).astype("datetime64[ns]")
        if truth.duplicated(["month", "i", "j"]).any():
            raise ValueError("Duplicate native model-input target rows.")
        frame = frame.merge(
            truth, on=["month", "i", "j"], how="left", validate="one_to_one", sort=False,
            indicator="_input_row",
        )
        if frame._input_row.ne("both").any():
            raise ValueError("A stored forecast has no matching origin row in the supplied model-input vintage.")
        frame = frame.drop(columns="_input_row")
        frame["target"] = nullable_correlation_labels(frame.target)
        frame["has_target"] = np.isfinite(frame.target)
        n_unlabeled += int((~frame.has_target).sum())
        for name in models:
            values = available[name].reindex(index).to_numpy(dtype=float)
            if not np.isfinite(values).all() or (np.abs(values) > 1 + 1e-7).any():
                raise ValueError(f"Incomplete/invalid stored forecast coverage for {name}.")
            frame[name] = np.clip(values, -1, 1).astype("float32")
        frame["target_month"] = target_months.to_timestamp(how="end").normalize()
        frame["window"] = int(result.window)
        for year, part in frame.groupby(frame.target_month.dt.year):
            folder = destination / "predictions" / "forecasts" / "predictions" / f"year={year}"
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / f"part-window-{result.window:03d}.parquet"
            part.to_parquet(output, index=False)
            files.append(output)
            count += len(part)
        stat = path.stat()
        sources.append(
            {"file": path.name, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        )
        del saved, result, available
        gc.collect()
    if not count:
        raise ValueError("The prespecified IDs have no stored test forecasts.")
    if input_fingerprint(model_inputs) != fingerprint:
        raise ValueError("Model inputs/source changed during export; discard this incomplete handoff and rerun.")
    metadata = {
        "forecast_kind": "stored_corrlib_forecasts",
        "forecast_description": "Exact stored projected test forecasts; exported without fitting or calling predict",
        "models": models,
        "assets": ids,
        "n_pair_month_rows": count,
        "n_rows_with_unknown_targets": n_unlabeled,
        "target_policy": "Retain all stored origin forecasts; score finite targets only",
        "input_fingerprint": fingerprint,
        "certifies_point_in_time": False,
        "target_start": str(min(seen)),
        "target_end": str(max(seen)),
        "source_run": str(source_run),
        "source_window_files": sources,
        "source_identity_note": "Window size/mtime recorded; full pickle hashes omitted to avoid a second multi-GB read",
        "output_sha256": {str(p.relative_to(destination)): file_digest(p) for p in files},
        "universe": "Explicit prespecified ID subset; origin eligibility and upstream target filtering still require audit",
        "realized_target": "Stored native model-input target, normally next-month intraday realized correlation",
        "training_performed": False,
    }
    (destination / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pending.unlink()
    return metadata
