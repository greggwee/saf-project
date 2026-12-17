"""Native-source, short forward-period and factor-attribution PDF supplement.

This module reads saved results only. It never refits a trading rule, changes
strategy choices, fills forecast gaps, or performs a full-universe backtest.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics import renderPDF
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from saf.evaluation.report import callout, chart, frame, heading, paragraph, table
from saf.evaluation.strategy_report import MODEL_LABELS, MODELS

CRSP_GUIDE = (
    "https://assets.contentstack.io/v3/assets/bltabf2a7413d5a8f05/"
    "bltb7f7b7bd614e55a3/6a71c517e35d02a71403136d/"
    "CRSP_US_Stock_Databases_Guide_for_Flat_File_Format_2_0.pdf#page=18"
)


def _number(value, digits=2):
    return f"{float(value):.{digits}f}" if np.isfinite(float(value)) else "n/a"


def _percent(value, digits=2):
    return f"{float(value):.{digits}%}" if np.isfinite(float(value)) else "n/a"


def _name(strategy):
    if strategy == "equal_weight":
        return "Equal weight"
    if strategy == "index_hold":
        return "CRSP index*"
    model = str(strategy).rsplit("__", maxsplit=1)[-1]
    return MODEL_LABELS.get(model, str(strategy))


def _select(summary, split):
    result = summary.loc[
        summary.case.eq("20stocks_63days")
        & summary.split.eq(split)
        & np.isclose(summary.cost_bps, 5)
    ]
    if result.empty or result.duplicated("strategy").any():
        raise ValueError(f"Need unique primary-case native {split} results.")
    return result.set_index("strategy")


def _native_table(c, selected, names, y, *, family_labels=False):
    rows = [["Strategy / method", "Period return", "Ann. vol.", "Net Sharpe", "Max drawdown"]]
    labels = {"gmv": "GMV", "momentum_tracking": "Momentum", "vol_target_ew": "Risk target"}
    for name in names:
        row = selected.loc[name]
        label = _name(name)
        if family_labels:
            family = str(name).rsplit("__", maxsplit=1)[0]
            label = f"{labels[family]} / {label}"
        rows.append(
            [
                label,
                _percent(row.ending_nav - 1),
                _percent(row.annual_volatility),
                _number(row.sharpe),
                _percent(row.max_drawdown),
            ]
        )
    return table(c, rows, [164, 100, 85, 75, 100], y, font_size=8.7, row_height=25)


def export_strategy_supplement(
    primary_study: Path, native_study: Path, audit_json: Path, output_path: Path
) -> None:
    """Create four independently numbered supplement pages from saved outputs.

    Native forward figures use Jan-Jun 2026 PERIOD return, not annualized CAGR.
    The short-period annualized volatility/Sharpe are descriptive, without
    confidence intervals. Factor attribution describes the original 2023-2025
    primary test; coverage counts come from the explicitly supplied audit JSON.
    """
    primary_study, native_study = Path(primary_study), Path(native_study)
    audit = json.loads(Path(audit_json).read_text())
    meta = json.loads((native_study / "manifest.json").read_text())
    summary = pd.read_csv(native_study / "summary.csv")
    original = pd.read_csv(primary_study / "summary.csv")
    attribution = pd.read_csv(primary_study / "factor_attribution.csv").fillna(
        {"strategy": "", "comparison": ""}
    )
    daily = pd.read_csv(native_study / "primary_daily_forward_2026.csv", parse_dates=["date"])
    forward = _select(summary, "forward_2026")
    source_check = _select(summary, "source_check")
    primary = original.loc[
        original.case.eq("20stocks_63days")
        & original.split.eq("test")
        & np.isclose(original.cost_bps, 5)
    ].set_index("strategy")
    names = [f"max_diversification__{model}" for model in MODELS] + ["equal_weight", "index_hold"]
    if not set(names) <= set(forward.index):
        raise ValueError("Missing a declared native maximum-diversification method/reference.")
    first, last = daily.date.min().to_period("M"), daily.date.max().to_period("M")
    n_months = int(forward.n_months.iloc[0])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Correlation strategy study: native-data and attribution supplement")
    c.setAuthor("SAF correlation project")

    def page(number, title, subtitle):
        return frame(
            c,
            number,
            title,
            subtitle,
            label="SUPPLEMENT / NATIVE RETURNS",
            page_count=4,
            kicker="CORRELATION PROJECT / ADDITIONAL CHECKS",
        )

    def body(text, y, **kwargs):
        return paragraph(c, text, y, **kwargs) - 12

    def finish(y, number):
        if y < 56:
            raise ValueError(
                f"Strategy supplement page {number} exceeds its content area ({y:.1f})."
            )
        c.showPage()

    y = page(
        1,
        "A short extension using native returns",
        f"Apply the frozen strategies to {first} through {last}. The 20-stock sample, 63-session volatility window and 5 bps costs stay fixed.",
    )
    y = body(
        "Stock P&amp;L now uses the team's native CRSP daily total returns. This supplement "
        "preserves the original 2023-2025 comparison and adds a separately frozen extension; "
        "it does not replace the original test or redesign a strategy after seeing these returns. "
        "The chart shows month-end wealth from one unit of capital.",
        y,
        size=9.5,
        leading=13.2,
    )
    plot = daily.loc[daily.strategy.isin(names)].sort_values(["strategy", "date"]).copy()
    plot["wealth"] = plot.groupby("strategy").net_return.transform(
        lambda values: (1 + values).cumprod()
    )
    plot["month"] = plot.date.dt.to_period("M").astype(str)
    wealth = plot.groupby(["month", "strategy"]).wealth.last().unstack("strategy")
    if wealth.reindex(columns=names).isna().any().any():
        raise ValueError("Native plotted portfolios must share complete monthly coverage.")
    lines = {_name(name): wealth[name] for name in names}
    lo, hi = float(wealth[names].min().min()), float(wealth[names].max().max())
    padding = max(0.02, (hi - lo) * 0.10)
    renderPDF.draw(
        chart(wealth.index, lines, height=198, limits=(max(0, lo - padding), hi + padding)),
        c,
        44,
        y - 198,
    )
    y -= 211
    y = _native_table(c, forward, names, y) - 14
    y = body(
        "<b>* CRSP index:</b> a hypothetical portfolio tracking the supplied CRSP S&amp;P 500 "
        "total-return index. It is an index reference rather than observed SPY ETF performance; "
        "implementable ETF tracking, spreads and fund expenses are not modeled.",
        y,
        size=9.1,
        leading=12.5,
    )
    y = callout(
        c,
        f"Only {n_months} historical extension months",
        "The return column is the actual period return. Annualized volatility and Sharpe are "
        "descriptive over this short window. No six-month confidence intervals or claim "
        "of statistical superiority is made. Equal weight and the index reference remain visible.",
        y,
    )
    finish(y, 1)

    y = page(
        2,
        "Keep the other 2026 outcomes visible",
        "The same native-data extension includes momentum, the equal-weight risk target and ordinary GMV. Favorable results are not retained in isolation.",
    )
    secondary_names = [
        f"{family}__{model}"
        for family in ["momentum_tracking", "vol_target_ew", "gmv"]
        for model in MODELS
    ]
    y = _native_table(c, forward, secondary_names, y, family_labels=True) - 17
    y = heading(c, "The simple references on the same dates", y)
    y = _native_table(c, forward, ["equal_weight", "index_hold"], y) - 15
    y = body(
        "Momentum keeps the same past-return ranks and 5% tracking-risk budget. The risk-target "
        "rule uses a 10% annual budget, without leverage. GMV minimizes predicted variance. "
        "Individual stock volatilities, execution and costs remain common.",
        y,
        size=9.3,
        leading=12.8,
    )
    y = (
        callout(
            c,
            "Use the same decision rule in every period",
            "Higher period return, lower risk and higher Sharpe answer different questions. "
            "The native study retains every declared family, both stock samples, both volatility "
            "windows and 0/5/10 bps costs in its CSVs. Those alternatives are sensitivities; they "
            "are not new choices selected to replace the primary case.",
            y,
        )
        - 12
    )
    revision = escape(str(meta.get("protocol_revision", "not recorded")))
    y = body(
        f"<b>Supplement protocol:</b> {revision}, committed before these 2026 allocation "
        "outcomes were calculated. Producer forecast-accuracy summaries through June 2026 had "
        "already been seen. This is a retrospective extension, not prospective performance.",
        y,
        size=8.8,
        leading=12,
    )
    finish(y, 2)

    y = page(
        3,
        "Do factor exposures explain the gain?",
        "A retrospective four-factor attribution describes the original 2023-2025 primary test. It is not a fitted trading signal or another strategy-selection step.",
    )
    y = body(
        "Compound net daily portfolio returns within each month, subtract the compounded "
        "daily-ledger RF once, and regress on market excess return, SMB, HML and momentum. "
        "For a Corrlib-minus-baseline active return, the common RF cancels. Factors are supplied "
        "in decimal units from the team's monthly FF file. Every regression keeps all 36 months.",
        y,
        size=9.6,
        leading=13.3,
    )
    rows = [["Corrlib minus comparison", "Ann. alpha", "HAC t", "Annual-alpha 95% interval"]]
    for family, label in [("max_diversification", "Max div"), ("momentum_tracking", "Momentum")]:
        for model in ["persistence", "daily_historical"]:
            selected = attribution.loc[
                attribution.kind.eq("active")
                & attribution.candidate.eq(f"{family}__corrlib")
                & attribution.benchmark.eq(f"{family}__{model}")
            ]
            if len(selected) != 1:
                raise ValueError(f"Need one active factor attribution for {family}/{model}.")
            row = selected.iloc[0]
            rows.append(
                [
                    f"{label} / {MODEL_LABELS[model]}",
                    _percent(row.annual_alpha_arithmetic),
                    _number(row.hac_t_alpha),
                    f"[{_percent(row.ci95_low)}, {_percent(row.ci95_high)}]",
                ]
            )
    y = table(c, rows, [194, 86, 65, 179], y, font_size=8.9, row_height=29) - 17
    y = heading(c, "Portfolio-level attribution provides context", y)
    rows = [["Corrlib portfolio", "Ann. alpha", "HAC t", "Annual-alpha 95% interval"]]
    for family, label in [
        ("max_diversification", "Maximum diversification"),
        ("momentum_tracking", "Momentum / tracking risk"),
    ]:
        selected = attribution.loc[
            attribution.kind.eq("portfolio") & attribution.strategy.eq(f"{family}__corrlib")
        ]
        if len(selected) != 1:
            raise ValueError(f"Need one portfolio factor attribution for {family}.")
        row = selected.iloc[0]
        rows.append(
            [
                label,
                _percent(row.annual_alpha_arithmetic),
                _number(row.hac_t_alpha),
                f"[{_percent(row.ci95_low)}, {_percent(row.ci95_high)}]",
            ]
        )
    y = table(c, rows, [194, 86, 65, 179], y, font_size=8.9, row_height=29) - 16
    y = body(
        "<b>Inference:</b> Newey-West/Bartlett HAC with 6 monthly lags, normal 95% intervals "
        "and no small-sample correction. Annual alpha and interval endpoints equal 12 times "
        "their monthly estimates; this is arithmetic annualization, not portfolio CAGR. "
        "The intervals are approximate with only 36 observations and do not adjust for the development search.",
        y,
        size=9.1,
        leading=12.6,
    )
    y = callout(
        c,
        "No established positive active factor alpha",
        "All four displayed active-alpha intervals include zero. These estimates describe "
        "conditional exposures and residual returns in one sample. A higher raw Sharpe relative "
        "to another covariance method does not by itself establish an independent source of alpha.",
        y,
    )
    finish(y, 3)

    y = page(
        4,
        "What prevents a full S&amp;P 500 claim?",
        "The native data improve provenance. Coverage and point-in-time eligibility still need to be resolved before running a full historical index-universe strategy.",
    )
    stats = audit["summary"]
    vendor = audit.get("twenty_stock_return_comparison_summary", stats)
    history_key = (
        "complete_historical_return_windows"
        if "complete_historical_return_windows" in stats
        else "complete63_session_histories"
    )
    n_origins = int(stats["n_origins"])
    origins = pd.DataFrame(audit["monthly_origin_coverage"])
    lo, hi = origins.target_month.min(), origins.target_month.max()
    y = body(
        f"<b>Coverage audit:</b> {n_origins} origins targeting {escape(str(lo))} to "
        f"{escape(str(hi))}, under the repository's membership/identifier conventions. "
        "The checks below overlap; they are not a sequence of nested filters.",
        y,
        size=9.3,
        leading=12.8,
    )
    rows = [["Audit check", "Origins passing"]]
    for title, key in [
        ("Complete pair-forecast matrix", "complete_forecast_matrices"),
        ("Complete required past-return histories", history_key),
        ("Exact intended eligible PIT stock universe", "exact_eligible_pit_universe"),
        ("All required origin coverage checks", "complete_origin_coverage"),
    ]:
        rows.append([title, f"{int(stats[key])} / {n_origins}"])
    y = table(c, rows, [374, 150], y, font_size=8.9, row_height=23) - 13
    y = body(
        f"The audit records {int(stats['missing_eligible_name_months'])} missing eligible "
        f"name-month entries and {int(stats['missing_pair_cells'])} missing pair cells. "
        "Some omissions involve subsequent leavers. This is a reason to investigate upstream "
        "coverage and timing, not proof of leakage. No stocks, months or missing forecasts are "
        "silently dropped or filled to manufacture a full-universe backtest.",
        y,
        size=9.1,
        leading=12.6,
    )
    y = heading(c, "The 20-stock source check is reassuring", y)
    vendor_keys = {
        "twenty_stock_crsp_yahoo_comparison_stock_days",
        "twenty_stock_crsp_yahoo_min_correlation",
        "twenty_stock_crsp_yahoo_diff_over_10bps",
    }
    vendor_text = (
        f"Over {int(vendor['twenty_stock_crsp_yahoo_comparison_stock_days']):,} pre-2023 "
        "stock-day comparisons, native and cached Yahoo returns have minimum correlation "
        f"{float(vendor['twenty_stock_crsp_yahoo_min_correlation']):.6f}; "
        f"{int(vendor['twenty_stock_crsp_yahoo_diff_over_10bps'])} differences exceed 10 bps. "
        if vendor_keys <= set(vendor)
        else ""
    )
    y = body(
        vendor_text + "The 2023-2025 maximum-diversification Sharpe comparison "
        "stays essentially unchanged:",
        y,
        size=9.1,
        leading=12.6,
    )
    rows = [["Correlation method", "Cached Yahoo", "Native CRSP"]]
    for model in MODELS:
        name = f"max_diversification__{model}"
        rows.append(
            [
                MODEL_LABELS[model],
                _number(primary.loc[name, "sharpe"], 4),
                _number(source_check.loc[name, "sharpe"], 4),
            ]
        )
    y = table(c, rows, [254, 135, 135], y, font_size=8.9, row_height=22) - 13
    y = body(
        "<b>Next:</b> obtain the missing origin-member forecasts and genuine HAR baseline; "
        "resolve pre-entry return histories and membership-date conventions; validate merger, "
        "delisting and exit settlement. The current 20-stock survivor result remains separate "
        "from this unfinished full-universe work.",
        y,
        size=9.1,
        leading=12.6,
    )
    y = body(
        f'<a href="{escape(CRSP_GUIDE, quote=True)}" color="#087F8C">CRSP official CIZ guide, p. 18</a>: '
        "DlyRet measures daily total return; DlyRetx is the price-return field. "
        "The native run uses supplied DlyRet directly, without adding a second dividend return.",
        y,
        size=8.3,
        leading=11,
    )
    finish(y, 4)
    c.save()
