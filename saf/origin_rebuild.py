"""Rebuild origin-complete pair features from existing private daily blocks/characteristics.

This repairs target-dependent row selection without requiring a new WRDS/TAQ pull. It does not
repair source publication lags, refit Corrlib, reconstruct absent returns, or alter old archives.
All dates use tz-naive New York session dates and caps are $ thousands.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from saf.characteristics import RANKED, loadings
from saf.grid import nyse_sessions
from saf.links import members_at
from saf.model_inputs import (
    ORIGIN_COVERAGE_CONTRACT,
    file_sha256,
    origin_feature_code_identity,
    origin_universe,
    validate_daily_block,
    validate_origin_chars,
    write_origin_feature_completion,
)
from saf.pairs import (
    EXP,
    FEATURES,
    TARGET,
    frc_features,
    load_window,
    pair_table,
    realized_features,
    sector_features,
    target_matrix,
)
from saf.realized import DailyBlock, Window, block_path
from saf.universe import load_segments


def rebuild_origin_features(source_dir, out_dir, start, end=None, *, segments_path, history_months=25):
    """Write full-origin pair files, independent universes and a completion/provenance manifest.

    ``source_dir`` contains ``daily/YYYY-MM.npz`` and full ``chars_YYYY-MM.parquet``. Require
    characteristics for every requested origin and its preceding snapshot, exactly matching the
    independent PIT membership in ``segments_path``. Require continuous past daily blocks from
    the later of the source's first block and the requested lookback, including the origin month.
    A missing next-month block is allowed: all future targets then stay NaN. Leading short
    histories are explicit in counts and the later origin-only feature-eligibility screen.

    Output must be new/empty. No source file is modified or copied; pass ``--daily-dir`` to the
    model-input builder. The manifest is written last and is not a claim that old forecasts have
    been repaired. Returns the JSON-serializable completion manifest.
    """
    source, out, segments_path = Path(source_dir), Path(out_dir), Path(segments_path)
    if history_months < 1:
        raise ValueError("history_months must be positive.")
    months = pd.period_range(start, end or start, freq="M")
    if months.empty:
        raise ValueError("No origin months requested.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Rebuild output must be empty; never mix origin-safe and legacy features.")
    daily_dir = source / "daily"
    available = sorted(p.stem for p in daily_dir.glob("????-??.npz"))
    if not available:
        raise ValueError(f"No daily blocks in {daily_dir}.")
    first_available = pd.Period(available[0], freq="M")
    segments = load_segments(segments_path)
    snapshots = pd.period_range(months[0] - 1, months[-1], freq="M")
    source_hashes = {str(segments_path.resolve()): file_sha256(segments_path)}
    chars_by_month, universes = {}, {}
    # Validate all origin membership before writing files. Never infer it from old pairs.
    for month in snapshots:
        path = source / f"chars_{month}.parquet"
        if not path.exists():
            raise ValueError(f"Missing full origin characteristics {path}.")
        chars = pd.read_parquet(path)
        required = {"permno", "mcap", "sector", "beta", *RANKED}
        if not required.issubset(chars.columns):
            raise ValueError(f"{month}: characters lack raw FRC inputs: {sorted(required - set(chars.columns))}.")
        ids = members_at(segments, nyse_sessions(str(month)).index[-1])
        if chars.permno.duplicated().any() or set(chars.permno) != set(ids):
            raise ValueError(f"{month}: characteristics do not match the complete independent PIT membership.")
        chars = chars.set_index("permno").reindex(ids).rename_axis("permno").reset_index()
        u = origin_universe(month, ids, chars.mcap.to_numpy())
        chars_by_month[str(month)] = validate_origin_chars(chars, u, month)
        universes[str(month)] = u
        source_hashes[str(path.resolve())] = file_sha256(path)
    histories = {}
    for month in months:
        first = max(month - history_months, first_available)
        history = pd.period_range(first, month, freq="M")
        missing = [str(m) for m in history if not block_path(daily_dir, str(m)).exists()]
        if history.empty or missing:
            raise ValueError(f"{month}: missing origin/past daily blocks {missing}; no silent gap filling.")
        histories[str(month)] = history
    out.mkdir(parents=True, exist_ok=True)
    for month, u in universes.items():
        u.to_parquet(out / f"origin_universe_{month}.parquet", index=False, compression="zstd")
    cache, counts = {}, []
    for month in months:
        history = histories[str(month)]
        keep_months = set(map(str, history)) | {str(month + 1)}
        cache = {m: b for m, b in cache.items() if m in keep_months}
        blocks = []
        for hist_month in history:
            key = str(hist_month)
            path = block_path(daily_dir, key)
            if key not in cache:
                cache[key] = validate_daily_block(DailyBlock.load(path), key)
            blocks.append(cache[key])
            source_hashes[str(path.resolve())] = file_sha256(path)
        chars = chars_by_month[str(month)]
        ids = universes[str(month)].permno.to_numpy(np.int64)
        dates = nyse_sessions(str(month)).index
        win = load_window(blocks, ids, dates[-1])
        feats, covs, kept, n_month = realized_features(win, dates[0])
        frc, filled = frc_features(covs, kept, loadings(chars.set_index("permno")).to_numpy())
        feats.update(frc)
        sectors = chars.sector.to_numpy(np.int8)
        feats.update(sector_features({key: feats[key] for key in EXP}, sectors))
        target_path = block_path(daily_dir, str(month + 1))
        target_status = "missing_future_block"
        target_block = None
        if target_path.exists():
            source_hashes[str(target_path.resolve())] = file_sha256(target_path)
            try:
                target_block = validate_daily_block(DailyBlock.load(target_path), str(month + 1))
                target_status = "full_calendar_container"
            except ValueError:
                # Future-container availability can change labels, never prevent an origin row.
                target_status = "invalid_future_container_labels_unavailable"
        feats[TARGET] = (target_matrix(Window.from_blocks([target_block], ids)) if target_block is not None
                         else np.full((len(ids), len(ids)), np.nan))
        pairs = pair_table(month, ids, feats, sectors, chars.mcap.to_numpy(), win.kept_days(), n_month)
        pairs.to_parquet(out / f"pairs_{month}.parquet", index=False, compression="zstd")
        chars.to_parquet(out / f"chars_{month}.parquet", index=False, compression="zstd")
        labeled = int(np.isfinite(pairs[TARGET]).sum())
        counts.append({"month": str(month), "n_members": len(ids), "n_pairs": len(pairs),
                       "n_pairs_labeled": labeled, "n_pairs_unlabeled": len(pairs) - labeled,
                       "n_pairs_finite_origin_features": int(np.isfinite(pairs[FEATURES]).all(axis=1).sum()),
                       "window_sessions": len(win.dates), "first_history_month": str(history[0]),
                       "target_block_available": target_path.exists(), "frc_filled": filled})
        counts[-1]["target_block_status"] = target_status
    manifest = {"coverage_contract": ORIGIN_COVERAGE_CONTRACT, "build_status": "complete",
                "target_used_for_row_selection": False, "source_daily_dir": str(daily_dir.resolve()),
                "source_file_sha256": source_hashes,
                "code_file_sha256": origin_feature_code_identity(),
                "origin_month_counts": counts, "history_months": history_months,
                "limitations": ["Source characteristic publication timing remains independently unverified.",
                                "Old model fits and forecast archives are unchanged; rebuild model inputs and refit/re-export.",
                                "Daily accounting returns and held-stock settlement gaps are not repaired here."]}
    (out / "origin_rebuild_manifest.json").write_text(json.dumps(manifest, indent=2))
    write_origin_feature_completion(out, months, builder="shared_daily_and_full_origin_chars")
    return manifest
