"""Export a six-page explanation and figures from the four evaluation results."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

PAGE_W, PAGE_H = letter
MARGIN = 44
WIDTH = PAGE_W - 2 * MARGIN
NAVY = colors.HexColor("#132A3A")
TEAL = colors.HexColor("#087F8C")
ORANGE = colors.HexColor("#D07A31")
TEXT = colors.HexColor("#253D4C")
MUTED = colors.HexColor("#596F7C")
RULE = colors.HexColor("#D8E3E8")
PALE = colors.HexColor("#F1F6F8")
LIGHT_TEAL = colors.HexColor("#EAF5F4")


def paragraph(c, text, y, *, x=MARGIN, width=WIDTH, size=10, leading=14, color=TEXT):
    style = ParagraphStyle(
        "body",
        fontName="Helvetica",
        fontSize=size,
        leading=leading,
        textColor=color,
        alignment=TA_LEFT,
        spaceAfter=0,
    )
    block = Paragraph(text, style)
    _, height = block.wrap(width, 700)
    block.drawOn(c, x, y - height)
    return y - height


def heading(c, text, y):
    return paragraph(c, text, y, size=12, leading=16, color=NAVY) - 9


def frame(
    c,
    page_number,
    title,
    subtitle,
    *,
    label="SIMULATED DATA",
    page_count=3,
    kicker="SECTION 5.2  /  PYTHON STARTER OUTPUT",
):
    c.setFillColor(TEAL)
    c.rect(0, PAGE_H - 10, PAGE_W, 10, fill=1, stroke=0)
    c.setFillColor(MUTED)
    c.setFont("Helvetica-Bold", 8)
    c.drawString(MARGIN, 751, kicker)
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 8)
    c.drawRightString(PAGE_W - MARGIN, 751, label)
    y = paragraph(c, title, 725, size=25, leading=29, color=NAVY) - 10
    y = paragraph(c, subtitle, y, size=10.2, leading=14.5, color=MUTED)
    c.setStrokeColor(RULE)
    c.line(MARGIN, 43, PAGE_W - MARGIN, 43)
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8)
    c.drawString(MARGIN, 28, "Correlation project  |  Generated from the saved Python outputs")
    c.drawRightString(PAGE_W - MARGIN, 28, f"{page_number} / {page_count}")
    return y - 22


def table(c, rows, widths, y, *, font_size=9.2, row_height=25):
    header_style = ParagraphStyle(
        "header",
        fontName="Helvetica-Bold",
        fontSize=8.2,
        leading=10.5,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "cell",
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size + 3,
        textColor=TEXT,
    )
    cells = [
        [
            Paragraph(
                escape(str(value)).replace("\n", "<br/>"), header_style if i == 0 else cell_style
            )
            for value in row
        ]
        for i, row in enumerate(rows)
    ]
    block = Table(cells, colWidths=widths, minRowHeights=[32] + [row_height] * (len(rows) - 1))
    block.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
            ]
        )
    )
    _, height = block.wrap(WIDTH, 700)
    block.drawOn(c, MARGIN, y - height)
    return y - height


def callout(c, title, text, y):
    body_style = ParagraphStyle(
        "callout", fontName="Helvetica", fontSize=9.6, leading=13.5, textColor=TEXT
    )
    body = Paragraph(f"<b>{escape(title)}</b><br/>{text}", body_style)
    _, body_h = body.wrap(WIDTH - 28, 300)
    height = body_h + 22
    c.setFillColor(LIGHT_TEAL)
    c.roundRect(MARGIN, y - height, WIDTH, height, 6, fill=1, stroke=0)
    c.setFillColor(TEAL)
    c.rect(MARGIN, y - height, 3, height, fill=1, stroke=0)
    body.drawOn(c, MARGIN + 14, y - 11 - body_h)
    return y - height


LABELS = {
    "corrlib": "Corrlib",
    "corrlib_ew": "Corrlib EW",
    "corrlib_vw": "Corrlib VW",
    "persistence": "Persistence",
    "persistence_ew": "Persistence EW",
    "persistence_vw": "Persistence VW",
    "historical": "Historical",
    "demo_smoothed": "Demo EWMA",
    "historical_ew": "Historical EW",
    "demo_smoothed_ew": "Demo EWMA EW",
    "historical_vw": "Historical VW",
    "demo_smoothed_vw": "Demo EWMA VW",
    "historical_mean": "Mean premium",
    "buy_and_hold": "Market hold",
    "cash": "Cash",
    "equal_weight": "Equal weight",
    "oracle_correlation": "Oracle corr*",
    "oracle_full_cov": "Oracle cov*",
}
PALETTE = [
    ORANGE,
    TEAL,
    colors.HexColor("#617785"),
    colors.HexColor("#8A6097"),
    colors.HexColor("#768C42"),
    NAVY,
]


def label(name):
    return LABELS.get(str(name), str(name))


def chart(months, series, height=220, limits=None):
    """Draw all saved monthly observations; legends wrap rather than overlap."""
    d = Drawing(WIDTH, height)
    p = LinePlot()
    legend_rows = int(np.ceil(len(series) / 3))
    p.x, p.y, p.width, p.height = 39, 30, WIDTH - 51, height - 43 - legend_rows * 18
    p.data = [list(enumerate(np.asarray(v, dtype=float))) for v in series.values()]
    p.joinedLines = True
    p.xValueAxis.valueMin, p.xValueAxis.valueMax = 0, len(months) - 1
    p.xValueAxis.valueSteps = np.unique(np.linspace(0, len(months) - 1, 6).astype(int)).tolist()
    p.xValueAxis.labelTextFormat = lambda v: str(months[min(round(v), len(months) - 1)])[:7]
    if limits is None:
        vals = np.concatenate([np.asarray(v, dtype=float) for v in series.values()])
        lo, hi = float(vals.min()), float(vals.max())
        margin = max(0.01, (hi - lo) * 0.08)
        limits = (min(0, lo - margin), hi + margin)
    p.yValueAxis.valueMin, p.yValueAxis.valueMax = limits
    p.yValueAxis.labelTextFormat = lambda v: f"{v:.2f}"
    for a in (p.xValueAxis, p.yValueAxis):
        a.strokeColor = RULE
        a.labels.fontName, a.labels.fontSize, a.labels.fillColor = "Helvetica", 8, MUTED
    p.yValueAxis.visibleGrid = True
    p.yValueAxis.gridStrokeColor = RULE
    p.yValueAxis.gridStrokeWidth = 0.35
    for i, name in enumerate(series):
        color = PALETTE[i % len(PALETTE)]
        p.lines[i].strokeColor, p.lines[i].strokeWidth = color, 1.1
        x, y = (i % 3) * WIDTH / 3, height - 9 - 18 * (i // 3)
        d.add(Line(x, y, x + 13, y, strokeColor=color, strokeWidth=1.4))
        d.add(String(x + 18, y - 3, label(name), fontName="Helvetica", fontSize=8, fillColor=NAVY))
    d.add(p)
    return d


def _wealth(monthly_daily):
    data = monthly_daily.copy()
    data["month"] = pd.to_datetime(data.date).dt.to_period("M").astype(str)
    return data.groupby(["month", "strategy"]).net_nav.last().unstack("strategy").sort_index()


def _portfolio_table(c, scores, y):
    rows = [["Strategy", "Net CAGR", "Ann. vol.", "Sharpe", "Max drawdown"]]
    for row in scores.itertuples(index=False):
        sharpe = f"{row.sharpe:.2f}" if np.isfinite(row.sharpe) else "n/a"
        rows.append(
            [
                label(row.strategy),
                f"{row.net_cagr:.2%}",
                f"{row.annual_volatility:.2%}",
                sharpe,
                f"{row.max_drawdown:.2%}",
            ]
        )
    return table(c, rows, [164, 90, 90, 70, 110], y, font_size=9, row_height=24)


def export_report(input_dir: Path, output_path: Path) -> None:
    """Create six pages from saved outputs; every displayed result comes from CSVs."""
    input_dir, output_path = Path(input_dir), Path(output_path)
    meta = json.loads((input_dir / "manifest.json").read_text())
    cfg = meta["config"]

    def read(name):
        return pd.read_csv(input_dir / f"{name}.csv")

    accuracy, monthly = read("accuracy_summary"), read("monthly_accuracy")
    intervals, covariance = read("loss_difference_intervals"), read("covariance_diagnostics")
    regressions, premium_scores = read("premium_regressions"), read("premium_scores")
    predictions = read("premium_predictions")
    market_scores, gmv_scores = read("market_summary"), read("gmv_summary")
    model_names = accuracy.model.tolist()
    if len(model_names) > 2:
        raise ValueError(
            "The six-page PDF supports two correlation methods. All-method CSVs are saved; select two methods for a PDF comparison."
        )
    benchmark = cfg["benchmark"]
    compared = next(name for name in model_names if name != benchmark)
    simulated = meta["data_kind"] == "simulated"
    demo_forecasts = (simulated and "forecast_source" not in meta) or meta.get(
        "forecast_kind"
    ) == "historical_placeholders"
    shared_persistence = meta.get("forecast_kind") == "archived_corrlib_with_persistence"
    stamp = (
        "SIMULATED DATA"
        if simulated
        else ("REAL RETURNS / PLACEHOLDER FORECASTS" if demo_forecasts else "SUPPLIED DATA")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Four tests of correlation forecasts")
    c.setAuthor("SAF correlation project")

    def page(number, title, subtitle):
        return frame(
            c,
            number,
            title,
            subtitle,
            label=stamp,
            page_count=6,
            kicker="CORRELATION PROJECT / FOUR EVALUATIONS",
        )

    def finish(y, number):
        if y < 56:
            raise ValueError(f"Report page {number} exceeds its content area ({y:.1f}).")
        c.showPage()

    def draw(plot, y):
        renderPDF.draw(plot, c, MARGIN, y - plot.height)
        return y - plot.height - 13

    y = page(
        1,
        "Four tests, one set of forecasts",
        "Separate forecasting accuracy, return predictability, market allocation, and portfolio diversification. Each answers a different question.",
    )
    for i, (number, name) in enumerate(
        [
            (meta["n_stocks"], "STOCKS"),
            (meta["n_models"], "CORRELATION METHODS"),
            (meta["n_test_months"], "TEST MONTHS"),
        ]
    ):
        x = MARGIN + i * (WIDTH + 12) / 3
        c.setFillColor(PALE)
        c.roundRect(x, y - 58, (WIDTH - 24) / 3, 58, 5, fill=1, stroke=0)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 24)
        c.drawString(x + 12, y - 29, str(number))
        c.setFillColor(MUTED)
        c.setFont("Helvetica-Bold", 7.5)
        c.drawString(x + 12, y - 46, name)
    y -= 78
    y = (
        paragraph(
            c,
            f"<b>Available forecast history:</b> {meta['history_start']} to {meta['history_end']}. "
            f"<b>Common test period:</b> {meta['test_start']} to {meta['test_end']}. Earlier observations train the premium regression.",
            y,
        )
        - 18
    )
    y = heading(c, "How the experiment works", y)
    rows = [
        ["Test", "What it asks", "What changes across methods"],
        [
            "1 / Accuracy",
            "Does the forecast resemble the next month's realized correlation?",
            "The pair correlation forecast",
        ],
        [
            "2 / Equity premium",
            "Does average correlation help predict next month's market excess return?",
            "The correlation predictor in the regression",
        ],
        [
            "3 / Market and cash",
            "Does that return forecast improve allocation after costs?",
            "The premium forecast; one fixed allocation rule",
        ],
        [
            "4 / GMV",
            "Does better estimated diversification reduce portfolio risk?",
            "The correlation matrix; one common variance estimate",
        ],
    ]
    y = table(c, rows, [95, 218, 211], y, font_size=9, row_height=47) - 18
    y = (
        callout(
            c,
            "What is being compared",
            "Historical uses the previous month's realized correlation. "
            "Demo EWMA averages earlier monthly estimates with a fixed smoothing rate of 0.25. "
            "It is a placeholder for your team's forecasts, not the proposed new method."
            if demo_forecasts
            else escape(
                meta.get(
                    "forecast_description",
                    "Archived forecasts are evaluated on identical dates and pairs. See the run manifest for sources and model names.",
                )
            ),
            y,
        )
        - 15
    )
    y = paragraph(
        c,
        f"<b>Fixed design:</b> {cfg['cost_bps']:g} bps per dollar bought or sold; first next-month close execution; "
        f"{cfg['variance_lookback']} past daily observations for volatility; long-only GMV with "
        f"{cfg['max_stock_weight']:.0%} maximum per stock. Market proxy: {escape(meta['market_proxy'])}.",
        y,
        size=9.4,
        leading=13,
    )
    finish(y, 1)

    y = page(
        2,
        "1 / Predict the correlation",
        "A forecast made at the end of month t is scored against the same subsequently realized month t+1 for every method. Self-correlations are excluded.",
    )
    rows = [["Method", "RMSE", "MAE", "Bias", "R2 vs baseline"]]
    for row in accuracy.itertuples(index=False):
        rows.append(
            [
                label(row.model),
                f"{row.rmse:.4f}",
                f"{row.mae:.4f}",
                f"{row.bias:+.4f}",
                f"{row.oos_r2_vs_benchmark:+.2%}",
            ]
        )
    y = table(c, rows, [164, 90, 90, 80, 100], y) - 15
    y = (
        paragraph(
            c,
            "Lower RMSE and MAE are better. Bias is forecast minus realized. R2 is the reduction in mean squared error relative to the baseline; it is not an investment return.",
            y,
            size=9.4,
            leading=13,
        )
        - 15
    )
    losses = monthly.pivot(index="target_month", columns="model", values="mse").sort_index()
    smooth = np.sqrt(losses.rolling(6, min_periods=1).mean())
    y = heading(c, "Trailing six-month forecast RMSE", y)
    y = draw(chart(smooth.index, {name: smooth[name] for name in model_names}, height=208), y)
    rows = [["Compared minus baseline", "Mean MSE diff.", "95% lower", "95% upper"]]
    for row in intervals.itertuples(index=False):
        rows.append(
            [
                label(row.model),
                f"{row.mean_mse_difference:+.5f}",
                f"{row.ci_95_low:+.5f}",
                f"{row.ci_95_high:+.5f}",
            ]
        )
    y = table(c, rows, [184, 114, 113, 113], y, row_height=25) - 12
    y = (
        paragraph(
            c,
            f"Negative differences favor the comparison method. Pair losses are averaged within each month before "
            f"{cfg['bootstrap_repetitions']:,} circular block resamples of {cfg['block_months']} months. "
            "The approximate interval preserves local time dependence and does not treat pairs sharing a stock as independent.",
            y,
            size=9.2,
            leading=12.7,
        )
        - 13
    )
    cv = covariance.groupby("model").covariance_rmse.mean()
    y = paragraph(
        c,
        "<b>Covariance check:</b> mean monthly entrywise RMSE, using common historical variances: "
        + "; ".join(f"{escape(label(name))}: {value:.4f}" for name, value in cv.items())
        + ". Covariance units are annualized decimal-return variance; the saved diagnostics also record PSD corrections.",
        y,
        size=9.2,
        leading=12.7,
    )
    finish(y, 2)

    y = page(
        3,
        "2 / Predict the equity premium",
        "Average the pair correlations, then estimate next month's market return minus the risk-free return. A correlation forecast and a return forecast are different objects.",
    )
    y = (
        callout(
            c,
            "The regression",
            "Next-month market excess return = intercept + beta x average correlation. "
            "The table's beta and t-statistic describe full-history association. OOS R2 comes from a separate expanding-window forecast, fitted only on previously observed returns and refitted annually.",
            y,
        )
        - 16
    )
    joined = regressions.merge(premium_scores, on="predictor", suffixes=("_regression", "_oos"))
    rows = [["Predictor", "Beta", "HAC t-stat", "Adj. R2", "OOS R2"]]
    for row in joined.itertuples(index=False):
        rows.append(
            [
                label(row.predictor),
                f"{row.beta:+.4f}",
                f"{row.hac_t_beta:+.2f}",
                f"{row.adjusted_r2:+.2%}",
                f"{row.oos_r2:+.2%}",
            ]
        )
    y = table(c, rows, [164, 90, 90, 90, 90], y, row_height=24) - 12
    y = (
        paragraph(
            c,
            "EW averages pairs equally; VW uses capped as-of market capitalizations when supplied. Without historical caps, only EW is reported. "
            "HAC uses 6 monthly lags. Macro controls are absent: this is a Section 5.2-style correlation-only experiment. "
            "OOS R2 compares return MSE with a past-mean premium forecast.",
            y,
            size=9.2,
            leading=12.7,
        )
        - 15
    )
    primary = f"{compared}_ew"
    p = predictions.loc[predictions.predictor == primary].sort_values("target_month")
    y = heading(c, "Realized market excess return and its forecast", y)
    y = draw(
        chart(
            p.target_month.tolist(),
            {
                "Realized excess": p.actual_excess_return,
                primary: p.predicted_excess_return,
                "Mean premium": p.historical_mean_forecast,
            },
            height=205,
        ),
        y,
    )
    y = paragraph(
        c,
        "Large realized-return fluctuations can remain even when correlation is forecast well. "
        + (
            "The default simulation contains no deliberately planted correlation-to-return relation; a small positive or negative OOS score can occur by chance."
            if simulated
            else "These return forecasts use observed historical relationships. A small historical comparison alone cannot establish reliable market-return predictability."
        ),
        y,
        size=9.4,
        leading=13,
    )
    finish(y, 3)

    y = page(
        4,
        "3 / Allocate between market and cash",
        "Use the return forecast to choose an allocation. Every predictor receives the same trading rule, volatility estimate, execution delay, and transaction costs.",
    )
    y = (
        paragraph(
            c,
            f"<b>Rule:</b> market weight = clip(predicted premium / ({cfg['risk_aversion']:g} x predicted monthly market variance), 0, 1). "
            "The remainder stays in cash. EW predictors are the primary experiment. Holdings drift between monthly rebalances.",
            y,
            size=9.7,
            leading=13.5,
        )
        - 16
    )
    wealth = _wealth(read("market_daily"))
    y = draw(chart(wealth.index, {name: wealth[name] for name in wealth.columns}, height=225), y)
    y = _portfolio_table(c, market_scores, y) - 14
    y = (
        paragraph(
            c,
            "The chart shows end-of-month wealth from one unit of capital. Net CAGR includes trading fees. "
            "Volatility and Sharpe use daily returns, annualized with 252 sessions. Drawdown includes the initial unit of capital.",
            y,
            size=9.2,
            leading=12.7,
        )
        - 14
    )
    y = callout(
        c,
        "Execution timing",
        "The signal is observed at month-end. Trades occur at the first session's close next month, "
        "after that day's return. New positions start earning returns after execution. The market-hold and cash benchmarks use the same start and end dates.",
        y,
    )
    finish(y, 4)

    y = page(
        5,
        "4 / Build minimum-variance portfolios",
        "Choose stock weights to minimize forecast portfolio variance, with no expected-return signal. Hold the volatility forecast and portfolio constraints fixed across correlation methods.",
    )
    y = (
        paragraph(
            c,
            "<b>Covariance = correlation x stock volatility x stock volatility.</b> "
            f"Each stock's variance uses {cfg['variance_lookback']} past daily returns. Correlation matrices receive an eigenvalue correction when needed. "
            "All portfolios are long-only, fully invested, and use the same concentration cap.",
            y,
            size=9.6,
            leading=13.3,
        )
        - 14
    )
    wealth = _wealth(read("gmv_daily"))
    y = draw(chart(wealth.index, {name: wealth[name] for name in wealth.columns}, height=210), y)
    y = _portfolio_table(c, gmv_scores, y) - 14
    y = (
        paragraph(
            c,
            "Equal weight is a simple allocation benchmark. Lower out-of-sample volatility is GMV's central criterion; "
            "CAGR, drawdown, Sharpe, and turnover provide additional context. Realized portfolio outcomes include drift and trading costs.",
            y,
            size=9.2,
            leading=12.7,
        )
        - 13
    )
    y = callout(
        c,
        "* Oracles are hindsight benchmarks",
        "Oracle corr uses next month's realized correlations with the same historical variances. "
        "Oracle cov uses the subsequent covariance of daily close returns when an intraday covariance store is not supplied. Neither is tradable. Their target definitions can differ; see the manifest. Minimizing future covariance does not guarantee the highest net Sharpe.",
        y,
    )
    finish(y, 5)

    y = page(
        6,
        "How to interpret and extend this",
        "The demo makes the evaluation mechanics visible. Evidence for the team's model requires genuinely archived forecasts and real, consistently prepared returns."
        if demo_forecasts
        else "These results evaluate supplied forecasts on the stated sample. Broader conclusions require a point-in-time universe, consistent return data and an audit of upstream model training.",
    )
    a = accuracy.set_index("model")
    gm = gmv_scores.set_index("strategy")
    ratio = 1 - gm.loc[compared, "annual_volatility"] / gm.loc[benchmark, "annual_volatility"]
    y = heading(c, "What this particular run shows", y)
    y = (
        paragraph(
            c,
            f"{escape(label(compared))} has correlation RMSE {a.loc[compared, 'rmse']:.4f}, "
            f"versus {a.loc[benchmark, 'rmse']:.4f} for {escape(label(benchmark))}. "
            f"Its GMV annual volatility is {gm.loc[compared, 'annual_volatility']:.2%}, "
            f"versus {gm.loc[benchmark, 'annual_volatility']:.2%}: a relative "
            f"{'reduction' if ratio >= 0 else 'increase'} of {abs(ratio):.1%}. "
            "Return-forecast scores and market/cash results must be assessed separately; better correlation accuracy does not guarantee a better market-timing strategy.",
            y,
            size=10,
            leading=14,
        )
        - 19
    )
    y = heading(
        c,
        "Replace the placeholder without changing the strategy"
        if demo_forecasts
        else "Keep the comparison reproducible as it expands",
        y,
    )
    for title, body in [
        (
            "1. Archive the inputs",
            "This run uses previously selected companies and cached adjusted Yahoo Finance prices. Selection uses present-day survivor knowledge; this is not a point-in-time index backtest. Security IDs are mapped explicitly."
            if shared_persistence
            else "Use one stable asset ID per company, daily total returns, monthly market excess/RF returns, and adjusted SPY prices. Preserve source data vintages and the forecast run.",
        ),
        (
            "2. Supply pair forecasts",
            "The shared archive contains corrlib only. Persistence copies prior-month realized correlation; it is not HAR. Both methods exclude the first archived target month because its preceding realized month is unavailable. Finalization by month-end is assumed."
            if shared_persistence
            else "For each method provide asof_month, target_month, stock_i, stock_j, model, correlation. Each forecast targets the following month. Every method needs the same dates and pairs, with complete matrices for GMV.",
        ),
        (
            "3. Preserve a training history",
            "Reserve earlier correlation forecasts and their subsequent market returns to fit the premium regression. Do not start trading at the first supplied forecast: the return model still needs past observations.",
        ),
        (
            "4. Keep the experiment fixed",
            "Use the same volatility model, dates, execution delay, fees, and weight constraints. Decide these settings before seeing which model wins. Keep oracles separately labelled.",
        ),
        (
            "5. Inspect the saved audit trail",
            "The results include pair errors, regression forecasts and fit dates, allocation decisions, stock weights, daily wealth, fees, turnover, configuration, and input file hashes.",
        ),
    ]:
        y = paragraph(c, f"<b>{title}</b><br/>{body}", y, size=9.6, leading=13.3) - 14
    y = callout(
        c,
        "Before reporting real performance",
        "Audit the provider's training and point-in-time universe. "
        "Supply delisting-inclusive returns: missing held-stock returns stop this suite. Add the paper's macro controls for a fuller replication. "
        "Realized monthly correlations remain noisy estimates, and block-bootstrap uncertainty is approximate.",
        y,
    )
    finish(y, 6)
    c.save()
