"""Six-page report of all fixed full-universe strategy results, read from CSVs.

Report generation never trains a model, chooses a strategy or changes a score.
The PDF retains controls, gross sensitivities, uncertainty and archive warnings.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics import renderPDF
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from saf.evaluation.report import (
    MARGIN,
    MUTED,
    NAVY,
    PALE,
    WIDTH,
    _wealth,
    callout,
    chart,
    frame,
    heading,
    paragraph,
    table,
)

_MODELS = ("corrlib", "shrinkage", "pca5")
_FAMILIES = ("maxdiv", "erc", "momentum_vol10")
_NAMES = {
    "corrlib": "Corrlib",
    "shrinkage": "LW shrinkage",
    "pca5": "PCA5",
    "equal_weight": "Equal weight",
    "fixed_momentum": "Fixed momentum",
    "maxdiv": "Maximum diversification",
    "erc": "Equal risk contribution",
    "momentum_vol10": "Momentum / risk control",
}
_RULES = {
    "maxdiv": (
        "Maximum diversification",
        "Choose stock weights that maximize predicted diversification, using the same stock volatilities.",
        (
            "The correlation matrix changes the stock mix. Common stock volatility, long-only constraints, "
            "the 25% stock target cap, execution dates and costs stay fixed. Equal weight is a common reference."
        ),
    ),
    "erc": (
        "Equal risk contribution",
        "Choose stock weights so forecast risk is spread across the securities.",
        (
            "The correlation matrix changes the forecast risk contributions and resulting weights. All methods use identical "
            "volatilities, equal target budgets and the same capital cap. A binding cap can prevent exact equality of contributions."
        ),
    ),
    "momentum_vol10": (
        "Momentum with risk control",
        "Keep one common momentum stock basket; use predicted risk to allocate between that basket and cash.",
        (
            "Every method holds the same risky stock mix. Exposure = min(10% / predicted annual basket volatility, 1). "
            "The rest is cash. Fixed momentum holds 100% of the same basket; leverage is not allowed."
        ),
    ),
}


def _name(value):
    text = str(value)
    return _NAMES.get(text.split("__")[-1], _NAMES.get(text, text))


def _number(value, *, percent=False, signed=False, digits=2):
    if not np.isfinite(value):
        return "n/a"
    return format(value, f"{'+' if signed else ''}.{digits}{'%' if percent else 'f'}")


def _performance(c, scores, y):
    rows = [["Method / control", "Net CAGR", "Ann. vol.", "Sharpe", "Drawdown"]]
    for row in scores.itertuples(index=False):
        rows.append(
            [
                _name(row.strategy),
                _number(row.net_cagr, percent=True),
                _number(row.annual_volatility, percent=True),
                _number(row.sharpe),
                _number(row.max_drawdown, percent=True),
            ]
        )
    return table(c, rows, [164, 90, 90, 70, 110], y, font_size=9, row_height=21)


def _ordered_scores(summary, names):
    selected = summary.set_index("strategy")
    missing = set(names) - set(selected.index)
    if missing or selected.index.has_duplicates:
        raise ValueError(
            f"Missing or duplicate strategy summary rows: {sorted(missing)}"
        )
    return selected.loc[names].reset_index()


def _calendar_table(c, rows, y):
    """Compact numeric annual-return table; retain a readable 8pt type size."""
    block = Table(rows, colWidths=[185, 113, 113, 113])
    block.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 1), (-1, -1), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    _, height = block.wrap(WIDTH, 700)
    block.drawOn(c, MARGIN, y - height)
    return y - height


def build_universe_strategy_report(input_dir: Path, output_path: Path) -> None:
    """Write six pages from saved strategy-study CSVs and its provenance manifest.

    Requires the three declared families and all three methods. The two original
    market/GMV summary CSVs are optional verified references. All displayed point
    estimates and intervals come from saved outputs. Calendar returns are actual
    compounded yearly outcomes; the final partial year is labelled explicitly.
    A content-area overflow raises rather than clipping the page silently.
    """
    input_dir, output_path = Path(input_dir), Path(output_path)
    meta = json.loads((input_dir / "manifest.json").read_text())
    cfg = meta["config"]

    def read(name):
        return pd.read_csv(input_dir / f"{name}.csv")

    summary, daily = read("strategy_summary"), read("strategy_daily")
    zero, intervals = read("zero_cost_summary"), read("paired_intervals")
    signals = read("signal_diagnostics")
    annual, basket = read("calendar_year_returns"), read("basket_variance_summary")
    coverage, risks = read("universe_coverage"), read("risk_input_diagnostics")
    if set(meta["families"]) != set(_FAMILIES) or set(meta["models"]) != set(_MODELS):
        raise ValueError(
            "Report requires all three declared families and correlation methods."
        )
    if len(intervals) != 6 or intervals.duplicated(["family", "benchmark"]).any():
        raise ValueError("Report must retain all six paired primary comparisons.")
    expected_pairs = {
        (family, model) for family in _FAMILIES for model in ("shrinkage", "pca5")
    }
    if set(zip(intervals.family, intervals.benchmark, strict=True)) != expected_pairs:
        raise ValueError(
            "The six paired comparison identifiers do not match the protocol."
        )
    period = f"{meta['test_start']} to {meta['test_end']}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Full-universe portfolio strategy comparison")
    c.setAuthor("SAF correlation project")
    stamp = (
        "SIMULATED QA"
        if meta.get("simulation", False)
        else "CONDITIONAL ARCHIVE / EXPLORATORY"
    )

    def page(number, title, subtitle):
        return frame(
            c,
            number,
            title,
            subtitle,
            label=stamp,
            page_count=6,
            kicker="FULL UNIVERSE / STRATEGY COMPARISON",
        )

    def finish(y, number):
        if y < 55:
            raise ValueError(
                f"Strategy report page {number} overflows its content area ({y:.1f})."
            )
        c.showPage()

    def plot(months, series, y, *, height=160):
        drawing = chart(months, {_name(k): v for k, v in series.items()}, height)
        renderPDF.draw(drawing, c, MARGIN, y - drawing.height)
        return y - drawing.height - 10

    # Page 1: distinguish forecasting from investing before comparing returns.
    y = page(
        1,
        "Three portfolio backtests",
        f"{period} / all securities in each supplied monthly forecast file. "
        "One fixed rule per strategy; the correlation method changes inside that rule.",
    )
    cards = [
        (
            f"{meta['min_stocks_per_month']}-{meta['max_stocks_per_month']}",
            "STOCKS PER MONTH",
        ),
        (str(meta["n_months"]), "COMMON TEST MONTHS"),
        (str(meta["n_strategies"]), "PORTFOLIOS, INCLUDING CONTROLS"),
    ]
    for i, (value, caption) in enumerate(cards):
        x = MARGIN + i * (WIDTH + 12) / 3
        c.setFillColor(PALE)
        c.roundRect(x, y - 56, (WIDTH - 24) / 3, 56, 5, fill=1, stroke=0)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(x + 10, y - 27, value)
        c.setFillColor(MUTED)
        c.setFont("Helvetica-Bold", 6.6)
        c.drawString(x + 10, y - 44, caption)
    y -= 70
    y = (
        callout(
            c,
            "Forecast accuracy and a backtest answer different questions",
            "The ERP test predicts next month's market return above RF and scores forecast error. A backtest "
            "turns information into positions, earns later returns, pays costs and measures investment outcomes. "
            "The earlier market/cash test uses an ERP regression; these three new stock-portfolio rules use risk "
            "matrices directly. They do not fit a new equity-premium model.",
            y,
        )
        - 14
    )
    rows = [["Fixed strategy", "What it does", "What the method changes"]]
    rows.extend(
        [
            [
                "Maximum diversification",
                "Seek stocks whose risks offset one another",
                "The stock-weight mix",
            ],
            [
                "Equal risk contribution",
                "Spread predicted risk across stocks",
                "The stock-weight mix",
            ],
            [
                "Momentum / 10% risk target",
                "Hold one common momentum basket plus cash",
                "Only the risky/cash exposure",
            ],
        ]
    )
    y = table(c, rows, [153, 210, 161], y, font_size=9, row_height=32) - 14
    references = []
    for filename, title, suffix in [
        ("original_market_summary", "Existing ERP market/cash", "_ew"),
        ("original_gmv_summary", "Existing stock GMV", ""),
    ]:
        if (input_dir / f"{filename}.csv").is_file():
            old = read(filename).set_index("strategy")
            references.append(
                [
                    title,
                    *[
                        _number(old.loc[f"{model}{suffix}", "sharpe"])
                        for model in _MODELS
                    ],
                ]
            )
    if references:
        y = heading(c, "Existing experiments / same verified sample and rules", y)
        y = (
            table(
                c,
                [["Net excess Sharpe", "Corrlib", "LW", "PCA5"], *references],
                [245, 93, 93, 93],
                y,
                row_height=20,
            )
            - 13
        )
    y = callout(
        c,
        "Interpret the full comparison, including unfavorable results",
        "The history has already been inspected. Rules were frozen for this extension, but these are exploratory "
        "results, not a new untouched holdout. Report all three families and both benchmarks. Selecting the family "
        "with the best historical Corrlib outcome cannot establish that the method is universally best.",
        y,
    )
    finish(y, 1)

    # Pages 2-4: same layout and every declared model for each strategy family.
    wealth = _wealth(daily)
    for number, family in enumerate(_FAMILIES, start=2):
        title, subtitle, explanation = _RULES[family]
        y = page(number, f"{number - 1} / {title}", subtitle)
        names = [f"{family}__{model}" for model in _MODELS]
        controls = (
            ["equal_weight"]
            if family != "momentum_vol10"
            else ["fixed_momentum", "equal_weight"]
        )
        y = _performance(c, _ordered_scores(summary, names + controls), y) - 10
        y = paragraph(c, escape(explanation), y, size=9.0, leading=12.2) - 11
        y = heading(c, "Net wealth / initial capital 1", y)
        y = plot(wealth.index, {name: wealth[name] for name in names + controls}, y)
        costs = zero.set_index("strategy")
        gross_line = "; ".join(
            f"{_name(model)} {_number(costs.loc[f'{family}__{model}', 'sharpe'])}"
            for model in _MODELS
        )
        y = (
            paragraph(
                c,
                f"<b>Fixed zero-cost sensitivity / excess Sharpe:</b> {escape(gross_line)}. "
                f"The primary table uses {cfg['cost_bps']:g} bps per actual dollar traded.",
                y,
                size=8.7,
                leading=11.5,
            )
            - 10
        )
        years = sorted(annual.year.unique())
        rows = [["Calendar return", "Corrlib", "LW", "PCA5"]]
        indexed = annual.set_index(["strategy", "year"])
        for year in years:
            item = indexed.loc[(names[0], year)]
            caption = (
                str(year)
                if not bool(item.partial_year)
                else f"{year} / {int(item.n_months)} months"
            )
            rows.append(
                [
                    caption,
                    *[
                        _number(indexed.loc[(name, year), "net_return"], percent=True)
                        for name in names
                    ],
                ]
            )
        y = _calendar_table(c, rows, y)
        finish(y, number)

    # Page 5: all paired intervals; no winner is selected using point estimates.
    y = page(
        5,
        "Uncertainty and risk control",
        "Compare Corrlib with each benchmark inside the same strategy. Different families are different rules.",
    )
    rows = [
        [
            "Family / benchmark",
            "Sharpe diff.",
            "Nominal 95% interval",
            "Adjusted interval",
        ]
    ]
    for family in _FAMILIES:
        for benchmark in ("shrinkage", "pca5"):
            item = intervals.loc[
                intervals.family.eq(family) & intervals.benchmark.eq(benchmark)
            ].iloc[0]
            rows.append(
                [
                    f"{_NAMES[family]} / {_name(benchmark)}",
                    _number(item.sharpe_difference, signed=True, digits=3),
                    f"[{item.sharpe_ci_low:+.3f}, {item.sharpe_ci_high:+.3f}]",
                    f"[{item.familywise_sharpe_ci_low:+.3f}, {item.familywise_sharpe_ci_high:+.3f}]",
                ]
            )
    y = table(c, rows, [184, 72, 134, 134], y, font_size=8.5, row_height=26) - 12
    level = float(intervals.familywise_interval_confidence.iloc[0])
    y = (
        paragraph(
            c,
            f"Differences are Corrlib minus benchmark; positive favors Corrlib. The adjusted intervals use {level:.4%} "
            "confidence per comparison (Bonferroni across six primary comparisons). An interval crossing zero does "
            "not establish a positive advantage. Even an interval above zero is exploratory evidence for this rule/sample, "
            "not general superiority. Both interval sets use the same paired month-block draws.",
            y,
            size=9.0,
            leading=12.3,
        )
        - 14
    )
    y = heading(c, "Momentum sleeve: matched risk-forecast diagnostic", y)
    rows = [["Method", "Variance MSE", "QLIKE", "Monthly vol. target MAE"]]
    for model in _MODELS:
        risk = basket.loc[basket.model.eq(model)].iloc[0]
        if model == "corrlib":
            value = (
                intervals.loc[intervals.family.eq("momentum_vol10")]
                .iloc[0]
                .monthly_vol_target_mae_corrlib
            )
        else:
            value = (
                intervals.loc[
                    intervals.family.eq("momentum_vol10")
                    & intervals.benchmark.eq(model)
                ]
                .iloc[0]
                .monthly_vol_target_mae_benchmark
            )
        rows.append(
            [
                _name(model),
                f"{risk.variance_mse:.6g}",
                f"{risk.qlike:.4f}",
                _number(value, percent=True),
            ]
        )
    y = table(c, rows, [144, 113, 100, 167], y, font_size=8.7, row_height=22) - 12
    y = (
        paragraph(
            c,
            "Lower diagnostic losses are better. Variance MSE/QLIKE compare each model's predicted risk for the same "
            "fixed momentum basket with whole-target-month daily realized covariance. Monthly volatility-target MAE "
            "measures each actual strategy's annualized monthly volatility error around 10%; it is noisy and reflects cash clipping. "
            "Higher exposure or CAGR alone does not demonstrate a better risk forecast. These diagnostics are separate from primary net Sharpe.",
            y,
            size=8.8,
            leading=12.0,
        )
        - 12
    )
    y = callout(
        c,
        "Approximate historical uncertainty",
        f"{cfg['block_months']}-month circular blocks, {cfg['bootstrap_repetitions']:,} repetitions, seed {cfg['seed']}. "
        "The sample spans only about six nonoverlapping one-year blocks. Extreme adjusted tails are imprecise, "
        "and adjustment for these six comparisons does not correct all earlier strategy exploration. Nominal volatility-ratio "
        "intervals and risk-target RMSE remain available in the paired CSV.",
        y,
    )
    finish(y, 5)

    # Page 6: enough method/provenance detail to connect the two pipelines.
    y = page(
        6,
        "Methods, files and limitations",
        "The correlations are upstream inputs. This extension changes portfolio construction, not the trained model.",
    )
    short_count = int(signals.neutral_signal_prior_used.sum())
    variance_count = int(risks.variance_prior_used.sum())
    missing_count = int(coverage.missing_pair_fills.sum())
    rows = [
        ["Shared choice", "Implementation"],
        [
            "Monthly universe",
            f"All {meta['min_stocks_per_month']}-{meta['max_stocks_per_month']} native forecast securities each month, including zero-weight targets. No future-return or survivor screen.",
        ],
        [
            "Benchmarks / stock risk",
            "Past 252-session standardized incomplete-history LW/PCA5; common available-observation stock variance, minimum 20 observations else origin-median prior; annualize by 252.",
        ],
        [
            "Momentum signal",
            "Compound months t-11 through t-1, skip origin month t. Complete histories get average-tie percentile ranks; incomplete histories get neutral 0.5, never an exclusion.",
        ],
        [
            "Trading / cash",
            f"First next-month close after existing holding returns; {cfg['cost_bps']:g} bps per actual dollar bought/sold. Same realized RF, terminal settlement once, no final liquidation.",
        ],
        [
            "Risk target / constraints",
            f"Target {cfg['target_volatility']:.0%} annual risk for momentum/cash; exposure capped at 100%. Long-only, no leverage, {cfg['max_weight']:.0%} per-stock target cap; weights can drift.",
        ],
        [
            "Audit / priors",
            f"{short_count:,} neutral momentum stock-month scores; {variance_count:,} stock-month variance priors; {missing_count:,} absent pair cells filled causally for investing, not fabricated targets.",
        ],
    ]
    y = table(c, rows, [146, 378], y, font_size=8.7, row_height=30) - 13
    y = (
        callout(
            c,
            "Conditional archive membership remains a material limit",
            "SVB and Signature are absent from the supplied March 2023 forecasts before their failures. The downstream "
            "ledger cannot restore absent forecasts; absolute performance can understate crisis exposure. These are full supplied-archive "
            "results, not an independently certified point-in-time S&amp;P 500 replication. Daily-close benchmarks and the trained "
            "intraday method also differ in sampling frequency, horizon and inputs.",
            y,
        )
        - 14
    )
    y = heading(c, "Inputs = / outputs =", y)
    y = (
        paragraph(
            c,
            "<b>Inputs:</b> native month/target_month/PERMNO pair forecasts; past daily stock total returns; verified monthly/delisting "
            "accounting sources; index session calendar; decimal FF RF. <b>Outputs:</b> monthly stock targets, signal/risk/optimizer "
            "diagnostics, daily primary-cost ledgers, primary and zero-cost summaries, yearly returns, six paired intervals and matched-basket "
            "variance losses. Preserve CSVs and manifest together; PDF generation only reads saved outputs.",
            y,
            size=9.0,
            leading=12.4,
        )
        - 13
    )
    y = (
        paragraph(
            c,
            "<b>Primary:</b> daily excess Sharpe = sqrt(252) x mean(net return - RF) / sample sd(net return - RF). "
            "Volatility uses daily net-return sample sd x sqrt(252); CAGR compounds wealth across calendar months. "
            "Calendar-year outcomes are not reset-ledger experiments. All families, controls and gross sensitivities remain reported. "
            "The best historical family is not independent evidence of the best forecasting method.",
            y,
            size=8.8,
            leading=12.0,
        )
        - 12
    )
    y = paragraph(
        c,
        f"<b>Provenance:</b> {escape(str(meta.get('git_revision', 'unknown')))}; "
        f"working-copy changes at run: {escape(str(meta.get('uncommitted_changes', 'unknown')))}. "
        "The manifest records source/code hashes, rules, the frozen protocol hash and any verified original-result references. "
        "Private forecasts, raw data and detailed results remain outside version control.",
        y,
        size=8.3,
        leading=11.2,
    )
    finish(y, 6)
    c.save()
