"""Render the frozen-protocol correlation strategy study from saved CSV outputs.

The report never selects a strategy, refits a model, or recomputes a backtest.
All displayed performance and risk numbers are read from the supplied study.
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

from saf.evaluation.report import (
    callout,
    chart,
    frame,
    heading,
    paragraph,
    table,
)

MODELS = ["corrlib", "persistence", "daily_historical"]
MODEL_LABELS = {
    "corrlib": "Corrlib",
    "persistence": "Persistence",
    "daily_historical": "Daily historical",
}
FAMILIES = {
    "max_diversification": "Max diversification",
    "momentum_tracking": "Momentum / tracking risk",
    "vol_target_ew": "Equal-weight risk target",
    "gmv": "GMV reference",
}
CASE_LABELS = {
    "20stocks_63days": "20 stocks / 63 days",
    "20stocks_252days": "20 stocks / 252 days",
    "8stocks_63days": "8 stocks / 63 days",
    "8stocks_252days": "8 stocks / 252 days",
}


def _number(value, digits=2):
    return f"{float(value):.{digits}f}" if np.isfinite(float(value)) else "n/a"


def _percent(value, digits=2):
    return f"{float(value):.{digits}%}" if np.isfinite(float(value)) else "n/a"


def _model(strategy):
    return str(strategy).split("__", maxsplit=1)[-1]


def _name(strategy):
    if strategy == "equal_weight":
        return "Equal weight"
    if strategy == "spy_hold":
        return "SPY hold"
    return MODEL_LABELS.get(_model(strategy), str(strategy))


def _family_rows(scores, family, *, references=True):
    names = [f"{family}__{model}" for model in MODELS]
    if references:
        names += ["equal_weight", "spy_hold"]
    lookup = scores.set_index("strategy")
    missing = set(names) - set(lookup.index)
    if missing:
        raise ValueError(f"Strategy report is missing expected results: {sorted(missing)}")
    return lookup.loc[names].reset_index()


def _portfolio_table(c, scores, y):
    rows = [["Method / reference", "Net CAGR", "Ann. vol.", "Net Sharpe", "Max drawdown"]]
    for row in scores.itertuples(index=False):
        rows.append(
            [
                _name(row.strategy),
                _percent(row.net_cagr),
                _percent(row.annual_volatility),
                _number(row.sharpe),
                _percent(row.max_drawdown),
            ]
        )
    return table(c, rows, [144, 95, 95, 85, 105], y, font_size=9, row_height=24)


def _wealth_plot(daily, names):
    selected = daily.loc[daily.strategy.isin(names)].copy()
    if selected.empty:
        raise ValueError("Strategy report requires primary test-period daily returns.")
    selected["date"] = pd.to_datetime(selected.date)
    selected = selected.sort_values(["strategy", "date"])
    selected["wealth"] = selected.groupby("strategy").net_return.transform(
        lambda values: (1 + values).cumprod()
    )
    selected["month"] = selected.date.dt.to_period("M").astype(str)
    wealth = selected.groupby(["month", "strategy"]).wealth.last().unstack("strategy")
    if wealth.reindex(columns=names).isna().any().any():
        raise ValueError("All reported strategies require identical monthly wealth coverage.")
    return wealth.index, {_name(name): wealth[name] for name in names}


def export_strategy_report(study_dir: Path, output_path: Path) -> None:
    """Create eight pages covering all prespecified tests and unfavorable results.

    study_dir contains summary/risk_summary/uncertainty/primary_daily CSVs and
    manifest.json. Original stock prices and forecast matrices are not required.
    """
    study_dir, output_path = Path(study_dir), Path(output_path)
    meta = json.loads((study_dir / "manifest.json").read_text())
    summary = pd.read_csv(study_dir / "summary.csv")
    risk = pd.read_csv(study_dir / "risk_summary.csv")
    uncertainty = pd.read_csv(study_dir / "uncertainty.csv")
    daily = pd.read_csv(study_dir / "primary_daily.csv")
    primary = meta.get("primary_case", "20stocks_63days")
    cost = float(meta.get("primary_cost_bps", meta.get("primarycost", 5)))
    base = summary.loc[summary.case.eq(primary) & np.isclose(summary.cost_bps, cost)]
    test = base.loc[base.split.eq("test")]
    if test.empty or test.duplicated("strategy").any():
        raise ValueError("Need unique primary-case test results for the strategy PDF.")
    if "case" in daily:
        daily = daily.loc[daily.case.eq(primary)]
    if "cost_bps" in daily:
        daily = daily.loc[np.isclose(daily.cost_bps, cost)]
    if "split" in daily:
        daily = daily.loc[daily.split.eq("test")]
    daily["date"] = pd.to_datetime(daily.date)
    first, last = daily.date.min().to_period("M"), daily.date.max().to_period("M")
    n_months = int(test.n_months.iloc[0])
    maxdiv = _family_rows(test, "max_diversification")
    max_lookup = maxdiv.set_index("strategy")
    candidate = max_lookup.loc["max_diversification__corrlib"]
    pers = max_lookup.loc["max_diversification__persistence"]
    hist = max_lookup.loc["max_diversification__daily_historical"]
    c_sharpe = float(candidate.sharpe)
    p_difference = c_sharpe - float(pers.sharpe)
    h_difference = c_sharpe - float(hist.sharpe)
    stamp = "ACTUAL FORECASTS / REAL RETURNS"
    if meta.get("data_kind") == "layout_mock":
        stamp = "MOCK LAYOUT / DO NOT REPORT"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Correlation forecasts: additional strategy study")
    c.setAuthor("SAF correlation project")

    def page(number, title, subtitle):
        return frame(
            c,
            number,
            title,
            subtitle,
            label=stamp,
            page_count=8,
            kicker="CORRELATION PROJECT / STRATEGY STUDY",
        )

    def finish(y, number):
        if y < 56:
            raise ValueError(f"Strategy report page {number} exceeds its content area ({y:.1f}).")
        c.showPage()

    def draw_family(family, y):
        selected = _family_rows(test, family)
        months, lines = _wealth_plot(daily, selected.strategy.tolist())
        renderPDF.draw(chart(months, lines, height=206), c, 44, y - 206)
        y -= 220
        return _portfolio_table(c, selected, y) - 14

    def body(text, y, **kwargs):
        return paragraph(c, text, y, **kwargs) - 12

    y = page(
        1,
        "A direct role for correlation forecasts",
        "Three portfolio experiments use the same return data, volatility estimates, execution and costs. The correlation method is the changing input.",
    )
    y = (
        callout(
            c,
            "What the reserved test shows",
            f"Maximum diversification using Corrlib has net Sharpe <b>{_number(c_sharpe)}</b>. "
            f"Its difference is <b>{p_difference:+.2f}</b> versus persistence and <b>{h_difference:+.2f}</b> "
            f"versus daily historical correlation. Equal-weight Sharpe is {_number(max_lookup.loc['equal_weight', 'sharpe'])}; "
            f"SPY Sharpe is {_number(max_lookup.loc['spy_hold', 'sharpe'])}. The later pages report risk, "
            "turnover and uncertainty alongside these comparisons.",
            y,
        )
        - 16
    )
    y = body(
        f"<b>Primary case:</b> {escape(CASE_LABELS.get(primary, primary))}; {first} to {last} "
        f"({n_months} months); {cost:g} bps per dollar bought or sold. "
        "All 20 stocks come from the original cached sample. The eight-stock sample and 252-day "
        "volatility window are disclosed sensitivities, not substitutes chosen for better results.",
        y,
    )
    y = heading(c, "How the experiments differ", y)
    y = (
        table(
            c,
            [
                ["Experiment", "Decision", "Role of the covariance forecast"],
                [
                    "Maximum diversification / main",
                    "Choose a diversified stock portfolio",
                    "Controls the diversification ratio",
                ],
                [
                    "Momentum / secondary",
                    "Tilt toward one common past momentum signal",
                    "Limits tracking risk relative to equal weight",
                ],
                [
                    "Risk target / secondary",
                    "Scale one fixed equal-weight stock basket",
                    "Sets the basket's exposure; the rest earns RF",
                ],
            ],
            [139, 185, 200],
            y,
            font_size=9,
            row_height=42,
        )
        - 16
    )
    y = heading(c, "Development before the reserved comparison", y)
    y = body(
        "Development: 2015-02 to 2020-12. Validation: 2021-01 to 2022-12. "
        "New-strategy test: 2023-01 to 2025-12. Six strategy families, two windows and two sample "
        "sizes were examined during development. Maximum diversification was selected as the main "
        "candidate after that screening; the stronger daily historical benchmark remained visible.",
        y,
        size=9.4,
        leading=13,
    )
    y = body(
        "<b>Limits:</b> the original eight-stock full-period aggregate results had already been seen. "
        "This is a reserved test for the new strategy design, not a pristine external dataset. "
        "The companies are survivors selected using present-day knowledge, not a point-in-time S&amp;P 500 universe.",
        y,
        size=9.4,
        leading=13,
    )
    protocol = str(meta.get("protocol_sha256", "not recorded"))[:16]
    revision = str(meta.get("protocol_revision", "not recorded"))[:12]
    y = body(
        f"<b>Protocol record:</b> revision {escape(revision)}; SHA-256 {escape(protocol)}...",
        y,
        size=8.5,
        leading=11,
    )
    finish(y, 1)

    y = page(
        2,
        "1 / Maximum diversification",
        "Give correlation a direct role in stock allocation, with fully invested long-only weights and a common 25% maximum per stock.",
    )
    y = body(
        "<b>Rule:</b> maximize the diversification ratio = weighted average stock volatility / "
        "predicted portfolio volatility. All covariance methods use the same individual stock "
        "volatilities. Correlation changes how much risk disappears through diversification.",
        y,
        size=9.6,
        leading=13.3,
    )
    y = draw_family("max_diversification", y)
    y = body(
        "Net Sharpe uses daily returns above the same historical RF series. Higher CAGR can "
        "reflect different risk exposure; annual volatility and drawdown are reported alongside it. "
        "The chart shows end-of-month wealth from the saved daily net returns.",
        y,
        size=9.2,
        leading=12.7,
    )
    y = callout(
        c,
        "Compare against both baselines",
        f"Corrlib's annual volatility is {_percent(candidate.annual_volatility)}, versus "
        f"{_percent(pers.annual_volatility)} for persistence and {_percent(hist.annual_volatility)} "
        "for daily historical correlation. A favorable comparison with only one baseline does not "
        "establish general superiority.",
        y,
    )
    finish(y, 2)

    y = page(
        3,
        "2 / One momentum signal, three risk views",
        "Use a common return signal so differences come from the covariance forecast's assessment of active risk.",
    )
    y = body(
        "<b>Signal:</b> rank each stock by its past 12-1 momentum, excluding the most recent "
        "month. <b>Rule:</b> maximize the same centered momentum rank score for all methods, "
        "subject to full investment, long-only weights, a 25% stock cap, and predicted annual "
        "tracking volatility no greater than 5% relative to equal weight.",
        y,
        size=9.6,
        leading=13.3,
    )
    y = draw_family("momentum_tracking", y)
    y = body(
        "The 5% tracking-risk budget is a fixed design choice. It is not fitted to the final "
        "returns. The momentum rank is a common ordering signal rather than an estimated expected "
        "return in percent. This strategy adds an economic objective while preserving a common alpha input.",
        y,
        size=9.2,
        leading=12.7,
    )
    y = callout(
        c,
        "What would count as useful improvement?",
        "A covariance estimate can support better risk-adjusted tilts, lower realized tracking "
        "risk or lower trading costs. A single favorable realized return does not distinguish "
        "forecast skill from chance. Read this secondary result alongside the primary candidate.",
        y,
    )
    finish(y, 3)

    y = page(
        4,
        "3 / Risk target for a fixed stock basket",
        "This experiment changes total risky exposure, without changing the relative stock weights or fitting an equity-premium regression.",
    )
    y = body(
        "<b>Rule:</b> hold min(1, 10% / predicted annual basket volatility) of capital in equal-weight "
        "stocks. Keep the rest in cash earning RF. The covariance forecast determines basket "
        "volatility. The 10% annual risk budget, no-leverage cap and monthly trading rule are identical.",
        y,
        size=9.6,
        leading=13.3,
    )
    y = draw_family("vol_target_ew", y)
    y = body(
        "A volatility target is an estimate, not a guarantee of realized volatility. A low-risk "
        "result may simply hold less stock exposure. Sharpe, drawdown, trading costs and the "
        "forecast-risk diagnostics must therefore be assessed together.",
        y,
        size=9.2,
        leading=12.7,
    )
    y = callout(
        c,
        "Why this is different from the original SPY/cash test",
        "The old experiment first tried to predict the market premium from average correlation. "
        "Here correlation directly estimates the risk of a known stock basket. No correlation-to-return "
        "regression or presumed ability to forecast the market's direction is required.",
        y,
    )
    finish(y, 4)

    y = page(
        5,
        "Does the forecast improve portfolio risk?",
        "Pair-level correlation accuracy, basket-variance accuracy and investment performance are separate measurements.",
    )
    y = body(
        "Score the <b>same fixed equal-weight basket</b> under every covariance estimate. "
        "Persistence carries forward the previous month's archived realized correlation; daily historical "
        "uses the same past close returns as the volatility estimator. Observed basket variance "
        "comes from subsequent daily close returns. QLIKE is a variance "
        "forecast loss; volatility RMSE and MAE compare forecast and observed annualized basket "
        "volatility. Lower values are better. These are risk-prediction scores, not portfolio Sharpes.",
        y,
        size=9.7,
        leading=13.5,
    )
    for window, title in [
        ("63days", "Primary: common 63-session stock volatilities"),
        ("252days", "Sensitivity: common 252-session stock volatilities"),
    ]:
        case = primary.replace("63days", window).replace("252days", window)
        part = risk.loc[risk.case.eq(case) & risk.split.eq("test")].set_index("model")
        y = heading(c, title, y)
        rows = [["Correlation method", "QLIKE", "Vol. RMSE", "Vol. MAE"]]
        for model in MODELS:
            if model not in part.index:
                raise ValueError(f"Missing test risk diagnostics for {case}/{model}.")
            row = part.loc[model]
            rows.append(
                [
                    MODEL_LABELS[model],
                    _number(row.qlike, 4),
                    _percent(row.volatility_rmse),
                    _percent(row.volatility_mae),
                ]
            )
        y = table(c, rows, [194, 110, 110, 110], y, font_size=9, row_height=25) - 19
    y = heading(c, "What can dilute a correlation improvement?", y)
    y = body(
        "<b>Covariance = stock volatility x correlation x stock volatility.</b> "
        "An inaccurate individual-volatility forecast can dominate a good correlation forecast. "
        "The 63- and 252-session estimators are applied equally to all methods; changing the "
        "volatility model for only Corrlib would not isolate its correlation contribution.",
        y,
        size=9.4,
        leading=13,
    )
    y = callout(
        c,
        "Match the quantity being scored",
        "The archived pair target is intraday realized correlation. Portfolio P&amp;L and the "
        "daily historical baseline use adjusted close returns. Those measurements need not coincide. "
        "The basket-risk scores address the actual daily-close portfolio risk, while the original "
        "pair-accuracy section remains a separate test.",
        y,
    )
    finish(y, 5)

    y = page(
        6,
        "Did earlier advantages survive?",
        "Report the same net excess Sharpe in development, validation and the reserved test. Keep unfavorable comparisons visible.",
    )
    rows = [["Strategy / method", "2015-20 dev", "2021-22 val", "2023-25 test"]]
    for family in ["max_diversification", "momentum_tracking", "vol_target_ew", "gmv"]:
        for model in MODELS:
            name = f"{family}__{model}"
            values = []
            for split in ["development", "validation", "test"]:
                selected = base.loc[base.split.eq(split) & base.strategy.eq(name)]
                if len(selected) != 1:
                    raise ValueError(f"Missing or duplicate Sharpe history for {name}/{split}.")
                values.append(_number(selected.sharpe.iloc[0]))
            title = FAMILIES[family].replace("Maximum", "Max") + " / " + MODEL_LABELS[model]
            rows.append([title, *values])
    for name in ["equal_weight", "spy_hold"]:
        values = [
            _number(base.loc[base.split.eq(split) & base.strategy.eq(name), "sharpe"].item())
            for split in ["development", "validation", "test"]
        ]
        rows.append([_name(name), *values])
    y = table(c, rows, [236, 96, 96, 96], y, font_size=8.5, row_height=22) - 16
    y = body(
        "Every period starts independently in cash; earlier price history is used only for "
        "past volatility and momentum calculations. The development screen examined more variants "
        "than this final protocol. The full screening results are retained rather than showing "
        "only the selected candidate.",
        y,
        size=9.3,
        leading=12.8,
    )
    y = callout(
        c,
        "A development winner is a hypothesis",
        "Maximum diversification was chosen after reviewing earlier results. Its final-period "
        "outcome is reported against persistence and the stronger daily-close historical benchmark, "
        "with both secondary experiments and the GMV reference. No final-period parameter adjustment "
        "is made to force a favorable result.",
        y,
    )
    finish(y, 6)

    y = page(
        7,
        "Check sensitivity, not just one result",
        "The primary design remains 20 stocks, 63 sessions and 5 bps. Other cases assess how dependent the conclusion is on that design.",
    )
    y = heading(c, "Maximum-diversification Sharpe across samples and windows", y)
    rows = [["Sample / volatility window", "Corrlib", "Persistence", "Daily historical"]]
    for case, case_label in CASE_LABELS.items():
        selected = summary.loc[
            summary.case.eq(case) & summary.split.eq("test") & np.isclose(summary.cost_bps, cost)
        ].set_index("strategy")
        rows.append(
            [
                case_label,
                *[
                    _number(selected.loc[f"max_diversification__{model}", "sharpe"])
                    for model in MODELS
                ],
            ]
        )
    y = table(c, rows, [209, 105, 105, 105], y, font_size=9, row_height=25) - 20
    y = heading(c, "Same primary portfolio design, different transaction costs", y)
    rows = [["Cost per dollar traded", "Corrlib", "Persistence", "Daily historical"]]
    for fee in [0, 5, 10]:
        selected = summary.loc[
            summary.case.eq(primary) & summary.split.eq("test") & np.isclose(summary.cost_bps, fee)
        ].set_index("strategy")
        rows.append(
            [
                f"{fee} bps",
                *[
                    _number(selected.loc[f"max_diversification__{model}", "sharpe"])
                    for model in MODELS
                ],
            ]
        )
    y = table(c, rows, [209, 105, 105, 105], y, font_size=9, row_height=25) - 20
    y = heading(c, "Trading demand in the primary case", y)
    rows = [["Maximum-diversification method", "Annual traded notional"]]
    for model in MODELS:
        selected = max_lookup.loc[f"max_diversification__{model}"]
        rows.append(
            [MODEL_LABELS[model], _number(selected.traded_notional_per_year, 2) + " x capital"]
        )
    y = table(c, rows, [314, 210], y, font_size=9, row_height=24) - 16
    y = body(
        "Costs apply to actual dollars bought plus sold after holdings drift, including the "
        "initial investment. There is no final liquidation. Lower turnover is an economically "
        "useful property even when gross return or risk comparisons are mixed. Use empirically "
        "documented fees when extending the study.",
        y,
        size=9.3,
        leading=12.8,
    )
    finish(y, 7)

    y = page(
        8,
        "How much evidence is there?",
        "A 36-month reserved comparison can suggest an economic use. It cannot establish broad superiority across markets or model choices.",
    )
    part = uncertainty.loc[
        uncertainty.case.eq(primary) & uncertainty.family.eq("max_diversification")
    ].sort_values(["block_months", "benchmark"])
    if part.empty:
        raise ValueError("Missing primary maximum-diversification uncertainty results.")
    rows = [
        [
            "Corrlib minus baseline",
            "Block",
            "Sharpe diff.",
            "95% interval",
            "Vol. ratio",
            "95% interval",
        ]
    ]
    for row in part.itertuples(index=False):
        rows.append(
            [
                MODEL_LABELS.get(_model(row.benchmark), str(row.benchmark)),
                f"{int(row.block_months)}m",
                f"{float(row.sharpe_difference):+.2f}",
                f"[{float(row.sharpe_ci_low):+.2f}, {float(row.sharpe_ci_high):+.2f}]",
                _number(row.volatility_ratio, 3),
                f"[{float(row.vol_ratio_ci_low):.4f}, {float(row.vol_ratio_ci_high):.4f}]",
            ]
        )
    y = table(c, rows, [124, 48, 77, 102, 69, 104], y, font_size=8.1, row_height=26) - 14
    y = body(
        "Paired month-block resampling keeps methods on the same dates. Six-month blocks "
        "are primary; twelve-month blocks are a sensitivity. A Sharpe-difference interval "
        "including zero is compatible with no difference; a volatility-ratio interval including "
        "one is compatible with equal risk. These conditional intervals do not correct for "
        "the full development search or upstream model selection.",
        y,
        size=9.3,
        leading=12.8,
    )
    y = heading(c, "What to improve next", y)
    for title, text in [
        (
            "Use the full point-in-time universe",
            "Add historical membership, entry/exit and delisting settlement; expand beyond 20 survivors without selecting stocks on final returns.",
        ),
        (
            "Keep the stronger benchmarks",
            "Request genuine HAR forecasts and retain daily historical covariance. Use matched volatility models and the same costs, calendar and constraints.",
        ),
        (
            "Test forward rather than redesigning on these results",
            "Freeze this protocol and evaluate later data or another genuinely unseen sample. Treat any new rule suggested by the final period as a new hypothesis.",
        ),
    ]:
        y = body(f"<b>{title}.</b> {text}", y, size=9.3, leading=12.8)
    y = heading(c, "Research foundations", y)
    references = [
        (
            "Choueifaty &amp; Coignard (2008): maximum diversification",
            "https://www.tobam.fr/wp-content/uploads/2014/12/TOBAM-JoPM-Maximum-Div-2008.pdf",
        ),
        (
            "Moreira &amp; Muir (2017): volatility-managed portfolios",
            "https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf",
        ),
        (
            "Patton (2011): volatility forecast losses and noisy proxies",
            "https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf",
        ),
    ]
    for title, url in references:
        y = body(
            f'<a href="{escape(url, quote=True)}" color="#087F8C">{title}</a>',
            y,
            size=8.7,
            leading=11.5,
        )
    y = body(
        "The capped inverse-volatility exposure rule is an adaptation, not a replication of "
        "Moreira and Muir's main inverse-variance rule. All generated tables and figures trace "
        "to this study's CSVs and manifest.",
        y,
        size=8.7,
        leading=11.5,
    )
    finish(y, 8)
    c.save()
