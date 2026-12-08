"""Summary-only files cannot become forecasts; stored forecasts export unchanged."""

import pickle
from types import SimpleNamespace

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
    with (source / "window_000.pkl").open("wb") as f:
        pickle.dump({"result": result}, f)
    truth = index.to_frame(index=False).rename(columns={"t": "month"})
    truth["target"] = [0.7, 0.8, 0.9]
    truth.iloc[[2, 0, 1]].to_parquet(folder / "part.parquet", index=False)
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
    assert metadata["training_performed"] is False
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
