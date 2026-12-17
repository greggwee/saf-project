"""Import corrlib's aggregate accuracy files without inventing missing matrices.

monthly_loss.t is the origin month; its observations are Frobenius squared-error
sums over the symmetric off-diagonal matrix. It is not a forecast correlation,
return, per-pair MSE, or an input to the premium/portfolio experiments.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.corrlib import file_digest


def import_run_summary(run_dir: Path, output_dir: Path, source_url: str | None = None) -> dict:
    """Verify monthly loss ratios against oos.csv and save honest section status."""
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty output folder for each imported run summary.")
    loss = pd.read_csv(run_dir / "monthly_loss.csv")
    reported = pd.read_csv(run_dir / "oos.csv")
    if not {"t", "HAR"} <= set(loss) or loss.empty:
        raise ValueError("Monthly loss input needs origin column t and the HAR loss.")
    origin = pd.PeriodIndex(pd.to_datetime(loss.t), freq="M")
    if origin.has_duplicates or list(origin) != list(
        pd.period_range(origin.min(), origin.max(), freq="M")
    ):
        raise ValueError(
            "Native monthly losses must have unique, ordered consecutive origin months."
        )
    models = list(loss.columns.drop("t"))
    loss[models] = loss[models].apply(pd.to_numeric, errors="raise")
    if (
        not np.isfinite(loss[models].to_numpy()).all()
        or (loss[models] < 0).any().any()
        or loss.HAR.sum() <= 0
    ):
        raise ValueError("Monthly losses must be finite, nonnegative and cover every model/month.")
    if not {"model", "period", "R2_EW", "R2_VW", "DM_p", "T"} <= set(reported):
        raise ValueError("oos.csv lacks the native full-period accuracy columns.")
    full = reported.loc[reported.period == "full"].set_index("model")
    if full.index.has_duplicates:
        raise ValueError("Duplicate full-period model summary rows.")
    rows = []
    for model in models:
        r2 = 1 - loss[model].sum() / loss.HAR.sum()
        vw, dm = np.nan, np.nan
        if model != "HAR":
            if model not in full.index:
                raise ValueError(f"Missing full-period accuracy row for {model}.")
            row = full.loc[model]
            if not np.isclose(r2, row.R2_EW, rtol=1e-7, atol=1e-9) or int(row["T"]) != len(loss):
                raise ValueError(
                    f"Monthly losses and published accuracy disagree for {model}; check run vintages."
                )
            vw, dm = row.R2_VW, row.DM_p
        rows.append(
            {
                "model": model,
                "n_months": len(loss),
                "mean_frobenius_squared_error": loss[model].mean(),
                "r2_ew_vs_HAR": r2,
                "producer_r2_vw_vs_HAR": vw,
                "producer_DM_p": dm,
            }
        )
    summary = pd.DataFrame(rows).sort_values("r2_ew_vs_HAR", ascending=False).reset_index(drop=True)
    monthly = loss.rename(columns={"t": "asof_month"}).copy()
    monthly["asof_month"] = origin.astype(str)
    monthly.insert(1, "target_month", (origin + 1).astype(str))
    readiness = {
        "data_kind": "actual_team_run_aggregate_results",
        "source_url": source_url,
        "n_months": len(loss),
        "n_models": len(models),
        "asof_start": str(origin.min()),
        "asof_end": str(origin.max()),
        "target_start": str((origin + 1).min()),
        "target_end": str((origin + 1).max()),
        "metric": "Native squared off-diagonal Frobenius error; 2 x sum of unique-pair squared errors",
        "recomputed": "EW relative R2 = 1 - sum(monthly model loss)/sum(monthly HAR loss); checked against oos.csv",
        "producer_only": "VW R2 and DM p-values copied from producer summary, not independently recomputed",
        "unavailable_pair_metrics": [
            "pair RMSE",
            "MAE",
            "bias",
            "calibration",
            "forecast matrix values",
        ],
        "sections": {
            "1_accuracy": "Actual aggregate matrix-loss comparison available; per-pair diagnostics require forecasts/targets",
            "2_equity_premium": "Pending pair forecasts or monthly EW/VW forecast levels, plus historical market/RF returns",
            "3_market_cash": "Pending Section 2 predictions plus SPY/RF inputs",
            "4_gmv": "Pending complete forecast matrices, stable security IDs and stock total returns",
        },
        "important": "Aggregate squared errors do not identify forecast correlation levels or portfolio weights. No Parts 2-4 performance has been calculated from these summaries.",
        "source_sha256": {p.name: file_digest(p) for p in sorted(run_dir.iterdir()) if p.is_file()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "native_matrix_accuracy.csv", index=False)
    monthly.to_csv(output_dir / "native_monthly_losses.csv", index=False)
    (output_dir / "section_readiness.json").write_text(json.dumps(readiness, indent=2) + "\n")
    return {"accuracy": summary, "monthly": monthly, "readiness": readiness}


def export_summary_report(result: dict, destination: Path) -> None:
    """Render the actual accuracy evidence and explicit missing-input status."""
    from reportlab.graphics import renderPDF
    from reportlab.pdfgen import canvas

    from saf.evaluation.report import MARGIN, chart, frame, heading, paragraph, table

    summary, monthly, info = result["accuracy"], result["monthly"], result["readiness"]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(destination), pagesize=(612, 792))
    c.setTitle("Actual corrlib run: accuracy and missing forecast handoff")
    y = frame(
        c,
        1,
        "Actual model results from Drive",
        "Imported team results, not simulated forecasts. These files summarize forecast errors; the correlation matrices themselves are not included.",
        label="TEAM RUN / AGGREGATE RESULTS",
        page_count=2,
        kicker="CORRELATION PROJECT / SHARED RUN AUDIT",
    )
    y = (
        paragraph(
            c,
            f"<b>Target months:</b> {info['target_start']} to {info['target_end']} ({info['n_months']} months). Native loss column t is the previous origin month; the importer advances it by one month.",
            y,
        )
        - 18
    )
    rows = [["Model", "EW R2 / HAR", "VW R2*", "DM p*", "Months"]]
    for r in summary.itertuples(index=False):
        rows.append(
            [
                r.model,
                f"{r.r2_ew_vs_HAR:+.2%}",
                f"{r.producer_r2_vw_vs_HAR:+.2%}"
                if np.isfinite(r.producer_r2_vw_vs_HAR)
                else "n/a",
                ("<0.0001" if r.producer_DM_p < 0.0001 else f"{r.producer_DM_p:.4f}")
                if np.isfinite(r.producer_DM_p)
                else "n/a",
                str(r.n_months),
            ]
        )
    y = table(c, rows, [166, 100, 96, 85, 77], y, row_height=25, font_size=8.5) - 16
    y = (
        paragraph(
            c,
            "EW R2 was independently reconstructed from the monthly loss sums and agrees with the team's oos.csv. Positive values mean lower squared matrix error than HAR. *VW and DM values are supplied producer results, not recalculated here.",
            y,
            size=9.3,
            leading=13,
        )
        - 17
    )
    y = heading(c, "What this establishes", y)
    y = (
        paragraph(
            c,
            "The selected corrlib forecast improves on HAR in this reported sample, while the BLT-style lasso has slightly lower total error than the selected model. These percentages are error reductions, not portfolio returns or Sharpe ratios.",
            y,
        )
        - 16
    )
    y = paragraph(
        c,
        "<b>Metric distinction:</b> the source contains squared Frobenius sums, with both symmetric off-diagonal entries counted. Without pair counts and forecast/target records we cannot recover pair RMSE, MAE, bias, calibration or individual matrix values. These native scores are kept separate from the earlier example's equal-month pair MSE.",
        y,
        size=9.3,
        leading=13,
    )
    if y < 50:
        raise ValueError("Summary report page 1 exceeds its content area.")
    c.showPage()
    y = frame(
        c,
        2,
        "What can run, and what is missing",
        "Use the model's stored forecast records to connect the remaining experiments. The saved summary tables cannot be inverted into correlation matrices.",
        label="TEAM RUN / AGGREGATE RESULTS",
        page_count=2,
        kicker="CORRELATION PROJECT / SHARED RUN AUDIT",
    )
    methods = [name for name in ["corrlib", "blt_lasso", "leg2_no_regime"] if name in monthly]
    gains = {name: (monthly.HAR - monthly[name]).cumsum() for name in methods}
    y = heading(c, "Cumulative squared-error gain over HAR", y)
    plot = chart(monthly.target_month, gains, height=180)
    renderPDF.draw(plot, c, MARGIN, y - plot.height)
    y -= plot.height + 20
    rows = [["Section", "Status from this folder"]]
    rows.extend(
        [
            [name, text]
            for name, text in [
                (
                    "1 Accuracy",
                    "Available: aggregate matrix-loss accuracy. Per-pair errors remain unavailable.",
                ),
                (
                    "2 Equity premium",
                    "Needs forecast correlation levels or EW/VW monthly averages, and market/RF returns.",
                ),
                ("3 Market/cash", "Needs Section 2 predictions plus SPY prices and RF."),
                (
                    "4 GMV",
                    "Needs complete forecast matrices, stock IDs and holding-period total returns.",
                ),
            ]
        ]
    )
    y = table(c, rows, [118, 406], y, row_height=37, font_size=9) - 17
    y = (
        paragraph(
            c,
            "<b>Required handoff:</b> the run's predictions/forecasts/predictions/year=YYYY/*.parquet files, with month,target_month,i,j,target,corrlib,HAR and optional historical caps. A fixed small stock subset is sufficient for a first connection test.",
            y,
            size=9.4,
            leading=13,
        )
        - 14
    )
    y = paragraph(
        c,
        "If only saved window pickles exist, the included export_evaluation_forecasts.py helper reads their stored test forecasts one window at a time, without training or predicting again. It must run in the producing model environment. The separate denoised daily matrices are realized measurements, not this model's archived next-month forecasts.",
        y,
        size=9.4,
        leading=13,
    )
    if y < 50:
        raise ValueError("Summary report page 2 exceeds its content area.")
    c.showPage()
    c.save()
