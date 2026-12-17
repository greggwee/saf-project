"""Saved fitted windows cannot silently survive a changed feature/input vintage."""

import json

import pytest

from saf.corrlib.inputs.provenance import (
    input_fingerprint,
    require_origin_coverage,
    require_saved_input_match,
)


@pytest.fixture
def inputs(tmp_path):
    features = tmp_path / "features"
    (features / "pairs" / "year=2020").mkdir(parents=True)
    (features / "columns.json").write_text(json.dumps({"features": ["example"]}))
    # These tests exercise artifact-vintage binding; loading tabular data is a
    # separate contract, tested by the actual Parquet loader integration suite.
    for name in (
        "market_daily.parquet",
        "labels.parquet",
        "pairs/year=2020/part.parquet",
    ):
        (features / name).write_bytes(b"frozen-source-vintage")
    return tmp_path


def test_exact_vintage_is_deterministic_and_can_be_reused(inputs):
    first = input_fingerprint(inputs)
    second = input_fingerprint(inputs)
    assert first == second
    assert set(first["artifact_sha256"]) == {
        "features/columns.json",
        "features/market_daily.parquet",
        "features/labels.parquet",
        "features/pairs/year=2020/part.parquet",
    }
    require_saved_input_match({"input_fingerprint": first}, second)


@pytest.mark.parametrize(
    "relative",
    [
        "features/pairs/year=2020/part.parquet",
        "features/market_daily.parquet",
        "features/labels.parquet",
        "features/columns.json",
    ],
)
def test_changed_model_inputs_refuse_old_window_fits(inputs, relative):
    before = input_fingerprint(inputs)
    with (inputs / relative).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        require_saved_input_match(
            {"input_fingerprint": before}, input_fingerprint(inputs)
        )


@pytest.mark.parametrize(
    "relative",
    [
        "features/origin_universe.parquet",
        "features/pair_eligibility/year=2020/part.parquet",
        "forecasts/splits.json",
    ],
)
def test_new_coverage_artifacts_and_window_definitions_invalidate_old_fits(
    inputs, relative
):
    before = input_fingerprint(inputs)
    path = inputs / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"origin-known-coverage")
    with pytest.raises(ValueError, match="does not match"):
        require_saved_input_match(
            {"input_fingerprint": before}, input_fingerprint(inputs)
        )


def test_legacy_untracked_fit_cannot_be_reexported_as_repaired(inputs):
    with pytest.raises(ValueError, match="Refit"):
        require_saved_input_match({"space": "fast"}, input_fingerprint(inputs))


def test_missing_and_incomplete_artifacts_stop_fitting(inputs):
    marker = inputs / "features" / ".incomplete_build"
    marker.touch()
    with pytest.raises(ValueError, match="incomplete"):
        input_fingerprint(inputs)
    marker.unlink()
    (inputs / "features" / "labels.parquet").unlink()
    with pytest.raises(ValueError, match="Incomplete model inputs"):
        input_fingerprint(inputs)


def test_producer_refuses_legacy_or_partial_origin_coverage(inputs):
    with pytest.raises(ValueError, match="provenance is missing"):
        require_origin_coverage(inputs)
    f = inputs / "features"
    (f / "origin_universe.parquet").touch()
    (f / "pair_eligibility").mkdir()
    (f / "pair_eligibility/part.parquet").touch()
    (f / "columns.json").write_text(
        json.dumps({"coverage_contract": "origin-universe-v1"})
    )
    audit = {
        "coverage_contract": "origin-universe-v1",
        "build_status": "complete",
        "target_used_for_row_selection": False,
        "market_universe_policy": "previous_month_independent_membership",
        "label_interval_source": "nyse_exchange_calendar",
    }
    (f / "origin_coverage.json").write_text(json.dumps(audit))
    require_origin_coverage(inputs)
    audit["target_used_for_row_selection"] = True
    (f / "origin_coverage.json").write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="incomplete or legacy"):
        require_origin_coverage(inputs)
