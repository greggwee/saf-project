"""Bind saved model windows to the exact input and model-source vintage.

Hashes identify artifacts; they do not certify publication timing, membership
history, source-data quality, or the completeness of a trading return ledger.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from saf.model_inputs import ORIGIN_COVERAGE_CONTRACT


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def input_fingerprint(run_dir: str | Path) -> dict:
    """Hash frozen feature artifacts and forecasting source, without reading pickles.

    Every JSON/Parquet artifact below ``features`` is included, plus an optional
    saved split definition. A newly completed target vintage is a different
    frozen input: this conservative historical-build guard requires a fresh fit.
    """
    root = Path(run_dir).resolve()
    features = root / "features"
    required = [
        features / name
        for name in ("columns.json", "market_daily.parquet", "labels.parquet")
    ]
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    if missing or not list((features / "pairs").rglob("*.parquet")):
        raise ValueError(
            f"Incomplete model inputs: {missing or ['features/pairs/*.parquet']}"
        )
    markers = [p for folder in (root, features) for p in folder.glob(".incomplete*")]
    if markers:
        raise ValueError(
            "Model-input build is incomplete; finish a fresh build before fitting."
        )
    files = sorted(
        p
        for p in features.rglob("*")
        if p.is_file() and p.suffix in {".json", ".parquet"}
    )
    splits = root / "forecasts" / "splits.json"
    if splits.exists():
        files.append(splits)
    artifacts = {str(p.relative_to(root)): _digest(p) for p in files}
    source_root = Path(__file__).resolve().parents[1]
    sources = {
        str(p.relative_to(source_root)): _digest(p)
        for p in sorted(source_root.rglob("*.py"))
    }
    payload = {
        "schema_version": 1,
        "artifact_sha256": artifacts,
        "model_source_sha256": sources,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "fingerprint_sha256": hashlib.sha256(encoded).hexdigest()}


def require_saved_input_match(
    saved: dict, current: dict, *, context: str = "window"
) -> None:
    """Refuse legacy or stale fits instead of re-exporting filtered old predictions."""
    prior = saved.get("input_fingerprint")
    if not prior:
        raise ValueError(
            f"{context}: saved fit has no input fingerprint. Refit into a fresh results "
            "folder using the rebuilt origin-safe inputs; exporting old predictions "
            "does not repair missing forecast rows."
        )
    if prior != current:
        raise ValueError(
            f"{context}: saved fit does not match the current frozen inputs/model source. "
            "Rebuild and refit affected windows in a fresh results folder."
        )


def require_origin_coverage(run_dir: str | Path) -> None:
    """Production fit/export requires a completed independent-origin input build.

    The general loader can still inspect a conditional legacy archive. This
    stricter producer entry point prevents that archive becoming a newly labeled
    repaired run merely because nullable-row logic was updated.
    """
    folder = Path(run_dir) / "features"
    paths = [
        folder / "columns.json",
        folder / "origin_coverage.json",
        folder / "origin_universe.parquet",
    ]
    if not all(p.is_file() for p in paths) or not list(
        (folder / "pair_eligibility").rglob("*.parquet")
    ):
        raise ValueError(
            "Origin coverage provenance is missing. Rebuild model inputs from "
            "independent origin universes before fitting/exporting repaired forecasts."
        )
    columns = json.loads(paths[0].read_text())
    audit = json.loads(paths[1].read_text())
    if (
        columns.get("coverage_contract") != ORIGIN_COVERAGE_CONTRACT
        or audit.get("coverage_contract") != ORIGIN_COVERAGE_CONTRACT
        or audit.get("build_status") != "complete"
        or audit.get("target_used_for_row_selection") is not False
        or audit.get("market_universe_policy")
        != "previous_month_independent_membership"
        or audit.get("label_interval_source") != "nyse_exchange_calendar"
    ):
        raise ValueError(
            "Origin coverage build is incomplete or legacy. Regenerate it with "
            "the corrected feature and model-input builders."
        )
