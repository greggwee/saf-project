"""Summary-only files cannot become forecasts; stored forecasts export unchanged."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.corrlib import prediction_files
from saf.evaluation.handoff import export_saved_forecasts
from saf.evaluation.summary import export_summary_report, import_run_summary


@pytest.fixture
def summary_run(tmp_path):
    root = tmp_path / "summary"
    root.mkdir()
    pd.DataFrame(
        {
            "t": ["2019-12-31", "2020-01-31", "2020-02-29"],
            "HAR": [10.0, 10.0, 10.0],
            "corrlib": [8.0, 8.0, 8.0],
            "blt_lasso": [7.0, 7.0, 7.0],
        }
    ).to_csv(root / "monthly_loss.csv", index=False)
    pd.DataFrame(
        {
            "model": ["corrlib", "blt_lasso"],
            "period": "full",
            "R2_EW": [0.2, 0.3],
            "R2_VW": [0.19, 0.29],
            "DM_p": [0.01, 0.005],
            "T": 3,
        }
    ).to_csv(root / "oos.csv", index=False)
    return root


def test_actual_summary_month_alignment_and_loss_metric(summary_run, tmp_path):
    imported = import_run_summary(summary_run, tmp_path / "out")
    result = imported["accuracy"].set_index("model")
    assert result.loc["corrlib", "r2_ew_vs_HAR"] == pytest.approx(0.2)
    assert result.loc["corrlib", "mean_frobenius_squared_error"] == pytest.approx(8.0)
    assert imported["readiness"]["target_start"] == "2020-01"
    assert imported["readiness"]["target_end"] == "2020-03"
    assert "pair_rmse" not in result
    assert not (tmp_path / "out" / "gmv_summary.csv").exists()


def test_summary_only_archive_has_actionable_missing_matrix_error(summary_run):
    with pytest.raises(FileNotFoundError, match="summary-only.*cannot reconstruct"):
        prediction_files(summary_run)


def test_summary_mixed_vintages_rejected(summary_run, tmp_path):
    file = summary_run / "oos.csv"
    values = pd.read_csv(file)
    values.loc[0, "R2_EW"] = 0.9
    values.to_csv(file, index=False)
    with pytest.raises(ValueError, match="disagree"):
        import_run_summary(summary_run, tmp_path / "out")


def test_summary_report_labels_missing_forecasts(summary_run, tmp_path):
    pytest.importorskip("reportlab")
    pypdf = pytest.importorskip("pypdf")
    imported = import_run_summary(summary_run, tmp_path / "out")
    file = tmp_path / "summary.pdf"
    export_summary_report(imported, file)
    reader = pypdf.PdfReader(file)
    assert len(reader.pages) == 2
    assert "matrices themselves are not included" in " ".join(
        reader.pages[0].extract_text().split()
    )
    assert "Needs complete forecast matrices" in " ".join(reader.pages[1].extract_text().split())


@pytest.fixture
def saved_window(tmp_path):
    pytest.importorskip("hmmlearn")
    pytest.importorskip("lightgbm")
    from saf.corrlib.inputs.provenance import input_fingerprint

    source, inputs = tmp_path / "run", tmp_path / "inputs"
    source.mkdir()
    folder = inputs / "features" / "pairs" / "year=2020"
    folder.mkdir(parents=True)
    # Unsorted pair order and shuffled label rows expose accidental row-order joins.
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2019-12-31"), 14593, 84788),
            (pd.Timestamp("2019-12-31"), 10107, 84788),
            (pd.Timestamp("2019-12-31"), 10107, 14593),
        ],
        names=["t", "i", "j"],
    )
    pred = pd.Series([0.2, 0.3, 0.4], index=index)
    result = SimpleNamespace(
        window=0, test_pred=pred, test_har=pred - 0.1, family_preds={"blt_lasso": pred + 0.01}
    )
    truth = index.to_frame(index=False).rename(columns={"t": "month"})
    truth["target"] = [0.7, 0.8, 0.9]
    truth.iloc[[2, 0, 1]].to_parquet(folder / "part.parquet", index=False)
    features = inputs / "features"
    contract = {"coverage_contract": "origin-universe-v1"}
    (features / "columns.json").write_text(json.dumps(contract))
    (features / "origin_coverage.json").write_text(json.dumps({
        **contract, "build_status": "complete", "target_used_for_row_selection": False,
        "market_universe_policy": "previous_month_independent_membership",
        "label_interval_source": "nyse_exchange_calendar",
    }))
    # The handoff hashes these completion artifacts; tabular schema/content is
    # exercised independently by builder/loader and actual-run integration tests.
    for name in ["market_daily.parquet", "labels.parquet", "origin_universe.parquet",
                 "pair_eligibility/year=2020/part.parquet"]:
        path = features / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen-complete-artifact")
    with (source / "window_000.pkl").open("wb") as f:
        pickle.dump({"result": result, "input_fingerprint": input_fingerprint(inputs)}, f)
    return source, inputs


def test_saved_forecasts_export_exact_subset_without_training(saved_window, tmp_path):
    source, inputs = saved_window
    out = tmp_path / "export"
    metadata = export_saved_forecasts(
        inputs, source, out, [10107, 84788], ["corrlib", "HAR", "blt_lasso"]
    )
    frame = pd.read_parquet(prediction_files(out)[0])
    assert len(frame) == 1
    assert frame.i.iloc[0] == 10107 and frame.j.iloc[0] == 84788
    assert frame.corrlib.iloc[0] == pytest.approx(0.3)
    assert frame.HAR.iloc[0] == pytest.approx(0.2)
    assert frame.blt_lasso.iloc[0] == pytest.approx(0.31)
    assert frame.target.iloc[0] == pytest.approx(0.8)
    assert frame.target_month.iloc[0] == pd.Timestamp("2020-01-31")
    assert frame.has_target.all()
    assert metadata["training_performed"] is False
    assert metadata["certifies_point_in_time"] is False
    assert not (out / ".incomplete_export").exists()
    with pytest.raises(FileExistsError):
        export_saved_forecasts(inputs, source, out, [10107, 84788])


def test_missing_stored_model_cannot_silently_be_substituted(saved_window, tmp_path):
    source, inputs = saved_window
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="no stored models"):
        export_saved_forecasts(inputs, source, out, [10107, 84788], ["corrlib", "unknown"])
    with pytest.raises(ValueError, match="incomplete"):
        prediction_files(out)
    with pytest.raises(ValueError, match="incomplete"):
        prediction_files(out / "predictions" / "forecasts" / "predictions")


def test_summary_csvs_alone_cannot_be_exported_as_forecasts(summary_run, tmp_path):
    with pytest.raises(FileNotFoundError, match="cannot recover forecasts"):
        export_saved_forecasts(tmp_path, summary_run, tmp_path / "export", [10107, 84788])


def _refresh_saved_vintage(source, inputs):
    from saf.corrlib.inputs.provenance import input_fingerprint

    path = source / "window_000.pkl"
    saved = pickle.loads(path.read_bytes())
    saved["input_fingerprint"] = input_fingerprint(inputs)
    path.write_bytes(pickle.dumps(saved))


def test_unknown_future_labels_preserve_stored_forecasts_and_explicit_flag(saved_window, tmp_path):
    source, inputs = saved_window
    path = inputs / "features/pairs/year=2020/part.parquet"
    truth = pd.read_parquet(path)
    truth["target"] = np.nan
    truth.to_parquet(path, index=False)
    _refresh_saved_vintage(source, inputs)
    out = tmp_path / "export"
    metadata = export_saved_forecasts(inputs, source, out, [10107, 14593, 84788])
    frame = pd.read_parquet(prediction_files(out)[0])
    assert len(frame) == 3 and frame.target.isna().all() and not frame.has_target.any()
    assert np.isfinite(frame[["corrlib", "HAR"]]).all().all()
    assert metadata["n_rows_with_unknown_targets"] == 3
    assert metadata["n_pair_month_rows"] == 3 and not metadata["certifies_point_in_time"]


def test_absent_origin_row_is_different_from_nullable_label(saved_window, tmp_path):
    source, inputs = saved_window
    path = inputs / "features/pairs/year=2020/part.parquet"
    truth = pd.read_parquet(path)
    truth = truth.loc[~((truth.i == 10107) & (truth.j == 84788))]
    truth.to_parquet(path, index=False)
    _refresh_saved_vintage(source, inputs)
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="no matching origin row"):
        export_saved_forecasts(inputs, source, out, [10107, 84788])
    assert (out / ".incomplete_export").exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_untracked_or_stale_saved_fits_cannot_be_reexported_as_repaired(
        saved_window, tmp_path, legacy):
    source, inputs = saved_window
    if legacy:
        path = source / "window_000.pkl"
        saved = pickle.loads(path.read_bytes())
        del saved["input_fingerprint"]
        path.write_bytes(pickle.dumps(saved))
    else:
        path = inputs / "features/pairs/year=2020/part.parquet"
        truth = pd.read_parquet(path)
        truth["target"] = np.nan
        truth.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="no input fingerprint|does not match"):
        export_saved_forecasts(inputs, source, tmp_path / "export", [10107, 84788])


def test_handoff_requires_completed_independent_origin_inputs(saved_window, tmp_path):
    source, inputs = saved_window
    (inputs / "features/origin_coverage.json").unlink()
    with pytest.raises(ValueError, match="Origin coverage provenance is missing"):
        export_saved_forecasts(inputs, source, tmp_path / "export", [10107, 84788])


def test_handoff_never_hides_invalid_infinite_observed_targets(saved_window, tmp_path):
    source, inputs = saved_window
    path = inputs / "features/pairs/year=2020/part.parquet"
    truth = pd.read_parquet(path)
    truth["target"] = np.inf
    truth.to_parquet(path, index=False)
    _refresh_saved_vintage(source, inputs)
    with pytest.raises(ValueError, match="never infinity"):
        export_saved_forecasts(inputs, source, tmp_path / "export", [10107, 84788])


def test_input_change_during_export_leaves_incomplete_marker(saved_window, tmp_path, monkeypatch):
    from saf.corrlib.inputs import provenance

    source, inputs = saved_window
    fingerprint = provenance.input_fingerprint(inputs)
    calls = []

    def changing_fingerprint(_):
        calls.append(1)
        return fingerprint if len(calls) == 1 else {"changed": True}

    monkeypatch.setattr(provenance, "input_fingerprint", changing_fingerprint)
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="changed during export"):
        export_saved_forecasts(inputs, source, out, [10107, 84788])
    assert (out / ".incomplete_export").exists()
    with pytest.raises(ValueError, match="incomplete"):
        prediction_files(out)
