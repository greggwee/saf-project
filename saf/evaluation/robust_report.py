"""Render exploratory robust-allocation results without selecting a winner.

Every displayed number is read from saved study CSVs. Previously exposed
history stays labelled exploratory on every page; rendering never fits a model
or changes an allocation, scoring period or benchmark.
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

MODELS = ["corrlib", "persistence", "daily_historical", "ledoit_wolf", "corrlib_blend50"]
MODEL_LABELS = {
    "corrlib": "Corrlib",
    "persistence": "Persistence",
    "daily_historical": "Daily historical",
    "ledoit_wolf": "Ledoit-Wolf corr",
    "corrlib_blend50": "Corrlib + daily 50/50",
}
FAMILIES = {
    "norm_gmv": "Norm-constrained GMV",
    "erc": "Equal risk contributions",
    "anchor_md50": "50/50 capital anchor",
    "smooth_md25": "Partial adjustment",
    "md_reference": "MD reference",
}
CASES = {
    "20stocks_ewma94": "20 / EWMA .94",
    "20stocks_sample63": "20 / sample 63",
    "8stocks_ewma94": "8 / EWMA .94",
    "8stocks_sample63": "8 / sample 63",
}


def _number(value, digits=2):
    return f"{float(value):.{digits}f}" if np.isfinite(float(value)) else "n/a"


def _percent(value, digits=2):
    return f"{float(value):.{digits}%}" if np.isfinite(float(value)) else "n/a"


def _label(strategy):
    if strategy == "equal_weight":
        return "Equal weight"
    if strategy == "index_hold":
        return "CRSP index*"
    return MODEL_LABELS.get(str(strategy).split("__", 1)[-1], str(strategy))


def _family_scores(scores, family, references=True):
    names = [f"{family}__{model}" for model in MODELS]
    if references:
        names += ["equal_weight", "index_hold"]
    lookup = scores.set_index("strategy")
    if lookup.index.has_duplicates or set(names) - set(lookup.index):
        raise ValueError("Report needs unique results for every declared method/reference.")
    return lookup.loc[names].reset_index()


def _portfolio_table(c, scores, y, *, period_return=False):
    rows = [
        [
            "Correlation / reference",
            "Period return" if period_return else "Net CAGR",
            "Ann. vol.",
            "Net Sharpe",
            "Max drawdown",
        ]
    ]
    for row in scores.itertuples(index=False):
        rows.append(
            [
                _label(row.strategy),
                _percent(row.period_return if period_return else row.net_cagr),
                _percent(row.annual_volatility),
                _number(row.sharpe),
                _percent(row.max_drawdown),
            ]
        )
    return table(c, rows, [160, 91, 91, 79, 103], y, font_size=8.6, row_height=23)


def _comparison_rows(scores, value="sharpe"):
    lookup = scores.set_index("strategy")
    rows = [["Construction", "Corrlib", "Persist.", "Daily", "LW corr", "50/50 corr"]]
    for family, title in FAMILIES.items():
        values = [lookup.loc[f"{family}__{model}", value] for model in MODELS]
        rows.append(
            [title, *[(_percent(v) if value == "period_return" else _number(v)) for v in values]]
        )
    return rows


def _wealth(daily, names, start, stop):
    chosen = daily.loc[daily.strategy.isin(names)].copy()
    chosen["date"] = pd.to_datetime(chosen.date)
    months = chosen.date.dt.to_period("M")
    chosen = chosen.loc[months.between(pd.Period(start, "M"), pd.Period(stop, "M"))]
    chosen = chosen.sort_values(["strategy", "date"])
    chosen["wealth"] = chosen.groupby("strategy").net_return.transform(lambda x: (1 + x).cumprod())
    chosen["month"] = chosen.date.dt.to_period("M").astype(str)
    wide = chosen.groupby(["month", "strategy"]).wealth.last().unstack("strategy")
    if wide.empty or wide.reindex(columns=names).isna().any().any():
        raise ValueError("Wealth curves require complete, matched strategy-month coverage.")
    return wide.index, {_label(name): wide[name] for name in names}


def export_robust_report(study_dir: Path, output_path: Path) -> None:
    """Build eight pages from saved robust-study results and optional screening CSVs."""
    study_dir, output_path = Path(study_dir), Path(output_path)
    if any(study_dir.glob(".incomplete*")):
        raise ValueError("Complete the study before rendering its report.")
    meta = json.loads((study_dir / "manifest.json").read_text())
    summary = pd.read_csv(study_dir / "summary.csv")
    diagnostics = pd.read_csv(study_dir / "diagnostics_summary.csv")
    daily = pd.read_csv(study_dir / "primary_daily.csv")
    primary = meta.get("primary_case", "20stocks_ewma94")
    cost = float(meta.get("primary_cost_bps", 5))
    display_split = "continuous_2017_2026"
    periods = meta.get("periods", {})
    start, stop = periods.get(display_split, ["2017-01", "2026-06"])
    base = summary.loc[summary.case.eq(primary) & np.isclose(summary.cost_bps, cost)]
    scores = base.loc[base.split.eq(display_split)]
    if scores.empty or scores.duplicated("strategy").any():
        raise ValueError("Need unique continuous-period primary-case strategy scores.")
    n_stocks = int(str(primary).split("stocks", 1)[0])
    cfg = meta.get("config", {})
    cap = float(cfg.get("max_stock_weight", 0.25))
    effective = float(cfg.get("effective_fraction", 0.5)) * n_stocks
    primary_family = meta.get("primary_family", "norm_gmv")
    lookup = scores.set_index("strategy")
    main = lookup.loc[f"{primary_family}__corrlib"]
    primary_diagnostics = diagnostics.loc[
        diagnostics.case.eq(primary) & diagnostics.split.eq(display_split)
    ].set_index("strategy")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Exploratory robust portfolio construction")
    c.setAuthor("SAF correlation project")

    def page(number, title, subtitle):
        return frame(
            c,
            number,
            title,
            subtitle,
            label="EXPLORATORY / PRIOR HISTORY EXPOSED",
            page_count=8,
            kicker="CORRELATION PROJECT / ROBUST ALLOCATION",
        )

    def body(text, y, **kwargs):
        return paragraph(c, text, y, **kwargs) - 12

    def finish(y, number):
        if y < 56:
            raise ValueError(f"Robust report page {number} exceeds content bounds ({y:.1f}).")
        c.showPage()

    def draw_family(family, y):
        # All five methods remain in the table. Six distinct curves fit the
        # shared palette; the separately labelled ensemble is tabulated.
        names = [f"{family}__{model}" for model in MODELS[:4]] + ["equal_weight", "index_hold"]
        months, lines = _wealth(daily, names, start, stop)
        plot = chart(months, lines, height=180)
        renderPDF.draw(plot, c, 44, y - plot.height)
        y -= plot.height + 12
        return _portfolio_table(c, _family_scores(scores, family), y) - 12

    y = page(
        1,
        "Improving portfolio construction",
        "A second set of allocation controls uses the same native returns and correlation archives. Strong benchmarks and unfavorable outcomes stay visible.",
    )
    y = (
        callout(
            c,
            "This is exploratory research",
            "All available return history was already examined in earlier research. Past-only calculations prevent implementation look-ahead, "
            "but do not turn this round into an independent test or remove research-selection bias.",
            y,
        )
        - 15
    )
    y = body(
        f"<b>Common display period:</b> {escape(str(start))} to {escape(str(stop))}; "
        f"{int(main.n_months)} months, {n_stocks} stocks, {cost:g} bps per dollar bought or sold. "
        "One ledger runs from February 2015 through June 2026. Positions, returns and fees carry across reporting boundaries.",
        y,
    )
    y = heading(c, "What changes in this round", y)
    y = (
        table(
            c,
            [
                ["Construction", "Fixed rule"],
                [
                    "Norm-constrained GMV / main",
                    f"Minimize forecast variance, with at least {effective:g} effective holdings and a {cap:.0%} capital cap.",
                ],
                [
                    "Equal risk contributions",
                    "Target equal shares of portfolio risk, subject to the same capital cap.",
                ],
                [
                    "50/50 capital anchor",
                    "Hold half equal weight and half maximum diversification.",
                ],
                [
                    "Partial adjustment",
                    "Move 25% toward the new maximum-diversification target each month; retain 75% of the previous target.",
                ],
                ["MD reference", "Unmodified maximum diversification with the same inputs."],
            ],
            [174, 350],
            y,
            font_size=9,
            row_height=40,
        )
        - 15
    )
    y = heading(c, "The primary construction on the fixed display period", y)
    y = body(
        f"Corrlib's norm-constrained GMV Sharpe is <b>{_number(main.sharpe)}</b>, versus "
        f"{_number(lookup.loc['norm_gmv__persistence', 'sharpe'])} for persistence, "
        f"{_number(lookup.loc['norm_gmv__daily_historical', 'sharpe'])} for daily historical and "
        f"{_number(lookup.loc['norm_gmv__ledoit_wolf', 'sharpe'])} for Ledoit-Wolf correlation. "
        f"Equal weight is {_number(lookup.loc['equal_weight', 'sharpe'])}. "
        "The main rule does not establish a Corrlib advantage in this comparison. Later pages separate construction improvements from model-specific gains.",
        y,
        size=9.4,
        leading=13,
    )
    y = body(
        f"Protocol: {escape(str(meta.get('protocol_revision', 'recorded in manifest')))}; "
        f"SHA-256 {escape(str(meta.get('protocol_sha256', 'not supplied'))[:18])}...",
        y,
        size=8.5,
        leading=11.5,
    )
    finish(y, 1)

    y = page(
        2,
        "1 / Constrain concentration in GMV",
        "Use a minimum-variance objective while limiting how concentrated its stock weights can become. The correlation method remains the changing input.",
    )
    y = body(
        f"<b>Rule:</b> long-only, fully invested, maximum stock weight {cap:.0%}, "
        f"and 1 / sum(weight squared) >= {effective:g}. Effective holdings measure concentration; "
        "they are not a count of nonzero positions. The floor is a fixed design choice.",
        y,
        size=9.5,
        leading=13,
    )
    y = draw_family("norm_gmv", y)
    y = body(
        "The chart rebases wealth for display only. It does not restart holdings at January 2017. "
        "All five methods, including the separate 50/50 correlation ensemble, appear in the table. "
        "Lower volatility and a broader stock mix do not guarantee a higher net Sharpe.",
        y,
        size=9,
        leading=12.5,
    )
    y = body(
        "* CRSP index is a hypothetical total-return index tracker, not observed SPY ETF execution. "
        "Its displayed-period turnover can be zero because the position was bought before the display period.",
        y,
        size=8.7,
        leading=12,
    )
    finish(y, 2)

    y = page(
        3,
        "2 / Balance contributions to risk",
        "Equal-risk construction asks each stock to contribute a similar share of forecast portfolio risk, rather than assigning the same capital to each stock.",
    )
    y = body(
        "<b>Risk share:</b> weight_i x (covariance x weights)_i / portfolio variance. "
        f"Target 1/{n_stocks} for each stock, with full investment and the same {cap:.0%} cap. "
        "A binding capital cap can prevent exact risk equality; diagnostics measure the remaining deviation.",
        y,
        size=9.5,
        leading=13,
    )
    y = draw_family("erc", y)
    erc = primary_diagnostics.loc["erc__corrlib"]
    y = body(
        f"<b>Corrlib diagnostics:</b> mean effective holdings {_number(erc.mean_effective_holdings, 1)}, "
        f"mean largest capital weight {_percent(erc.mean_largest_weight)}, "
        f"mean maximum risk-share deviation {_percent(erc.mean_risk_budget_deviation)}. "
        "A construction can be more stable while differences among correlation methods remain small.",
        y,
        size=9,
        leading=12.5,
    )
    finish(y, 3)

    y = page(
        4,
        "3 / Anchor weights and reduce trading",
        "Compare two simple construction controls with maximum diversification using exactly the same volatility inputs and return period.",
    )
    y = body(
        "<b>Capital anchor:</b> 50% equal weight + 50% new maximum-diversification weights. "
        "<b>Partial adjustment:</b> 25% new maximum-diversification weights + 75% previous target weights, initialized at equal weight.",
        y,
    )
    rows = [["Construction / Sharpe", "Corrlib", "Persist.", "Daily", "LW corr", "50/50 corr"]]
    for family in ["md_reference", "anchor_md50", "smooth_md25"]:
        rows.append(
            [
                FAMILIES[family],
                *[_number(lookup.loc[f"{family}__{model}", "sharpe"]) for model in MODELS],
            ]
        )
    y = table(c, rows, [159, 73, 73, 73, 73, 73], y, font_size=8.6, row_height=28) - 18
    y = heading(c, "Corrlib construction changes on the same dates", y)
    rows = [["Construction", "Net CAGR", "Ann. vol.", "Net Sharpe", "Traded / year"]]
    for family in ["md_reference", "anchor_md50", "smooth_md25"]:
        row = lookup.loc[f"{family}__corrlib"]
        rows.append(
            [
                FAMILIES[family],
                _percent(row.net_cagr),
                _percent(row.annual_volatility),
                _number(row.sharpe),
                _number(row.traded_notional_per_year),
            ]
        )
    y = table(c, rows, [164, 90, 90, 90, 90], y, font_size=8.8, row_height=28) - 16
    y = (
        callout(
            c,
            "Two distinct kinds of improvement",
            "A better construction rule can improve every correlation method. Evidence for Corrlib specifically "
            "requires comparing correlation methods inside the same construction. The 50/50 correlation ensemble "
            "is a hybrid forecast and is labelled separately from pure Corrlib.",
            y,
        )
        - 15
    )
    y = body(
        "Partial adjustment is a fixed target-smoothing rule, not an optimizer of actual trading costs. "
        "The self-financing ledger still calculates trades from drifted holdings and charges fees on dollars actually bought and sold. "
        "Fewer trades can help costs while slowing response to useful new forecasts.",
        y,
        size=9.3,
        leading=13,
    )
    finish(y, 4)

    y = page(
        5,
        "Every recent period stays visible",
        "These are reporting slices of the same continuous ledger. The earlier 2023-2025 and January-June 2026 histories were already exposed before this round.",
    )
    exposed = base.loc[base.split.eq("exposed_2023_2025")]
    latest = base.loc[base.split.eq("historical_2026")]
    y = heading(c, "2023-2025: net annualized excess Sharpe", y)
    y = (
        table(
            c, _comparison_rows(exposed), [159, 73, 73, 73, 73, 73], y, font_size=8.5, row_height=25
        )
        - 12
    )
    refs = exposed.set_index("strategy")
    y = body(
        f"Common references: equal-weight Sharpe {_number(refs.loc['equal_weight', 'sharpe'])}; "
        f"CRSP index Sharpe {_number(refs.loc['index_hold', 'sharpe'])}.",
        y,
        size=9,
        leading=12.5,
    )
    y = heading(c, "January-June 2026: actual net six-month return", y)
    y = (
        table(
            c,
            _comparison_rows(latest, "period_return"),
            [159, 73, 73, 73, 73, 73],
            y,
            font_size=8.5,
            row_height=25,
        )
        - 12
    )
    refs = latest.set_index("strategy")
    y = body(
        f"Common references: equal-weight return {_percent(refs.loc['equal_weight', 'period_return'])}; "
        f"CRSP index return {_percent(refs.loc['index_hold', 'period_return'])}. "
        "These are period returns, not annualized CAGR. Six months is short, and the same data were already examined in the previous round.",
        y,
        size=9,
        leading=12.5,
    )
    finish(y, 5)

    y = page(
        6,
        "Sensitivity and concentration diagnostics",
        "Keep the declared sample, volatility and cost variants together. A favorable alternative is not substituted for the main case after observing results.",
    )
    y = heading(c, "Primary norm-constrained GMV: Sharpe across sample / volatility", y)
    rows = [["Case", "Corrlib", "Persist.", "Daily", "LW corr", "50/50 corr"]]
    for case, case_label in CASES.items():
        selected = summary.loc[
            summary.case.eq(case)
            & summary.split.eq(display_split)
            & np.isclose(summary.cost_bps, cost)
        ].set_index("strategy")
        rows.append(
            [
                case_label,
                *[_number(selected.loc[f"norm_gmv__{model}", "sharpe"]) for model in MODELS],
            ]
        )
    y = table(c, rows, [159, 73, 73, 73, 73, 73], y, font_size=8.5, row_height=23) - 14
    y = heading(c, "Primary sample / volatility: Sharpe across trading costs", y)
    rows = [["Cost / dollar traded", "Corrlib", "Persist.", "Daily", "LW corr", "50/50 corr"]]
    for fees in [0, 5, 10]:
        selected = summary.loc[
            summary.case.eq(primary)
            & summary.split.eq(display_split)
            & np.isclose(summary.cost_bps, fees)
        ].set_index("strategy")
        rows.append(
            [
                f"{fees:g} bps",
                *[_number(selected.loc[f"norm_gmv__{model}", "sharpe"]) for model in MODELS],
            ]
        )
    y = table(c, rows, [159, 73, 73, 73, 73, 73], y, font_size=8.5, row_height=23) - 14
    y = heading(c, "Corrlib: concentration and forecast risk-budget diagnostics", y)
    rows = [["Construction", "Eff. holdings", "Largest weight", "Risk-share deviation"]]
    for family, family_label in FAMILIES.items():
        row = primary_diagnostics.loc[f"{family}__corrlib"]
        rows.append(
            [
                family_label,
                _number(row.mean_effective_holdings, 1),
                _percent(row.mean_largest_weight),
                _percent(row.mean_risk_budget_deviation),
            ]
        )
    y = table(c, rows, [194, 105, 105, 120], y, font_size=8.4, row_height=23) - 12
    y = body(
        "Values are means of monthly diagnostics. Risk-share deviation is the largest absolute departure from 1/N, "
        "averaged over months; equal contribution is an objective only for ERC. Effective holdings quantify capital concentration, not independent risk factors.",
        y,
        size=8.8,
        leading=12,
    )
    finish(y, 6)

    y = page(
        7,
        "What the additional search did and did not show",
        "Retain the search history and distinguish an engineering improvement from a new empirical discovery.",
    )
    screening = study_dir / "development_screening" / "summary_dev_validation_only.csv"
    if screening.is_file():
        earlier = pd.read_csv(screening)
        rows = [["Earlier Corrlib check / sample 63", "2015-2020 Sharpe", "2021-2022 Sharpe"]]
        for strategy, title in [
            ("maxdiv__corrlib", "Maximum diversification"),
            ("erc__corrlib", "Equal-risk construction"),
            ("smooth25__corrlib", "Partial adjustment"),
            ("trend_maxdiv__corrlib", "Ten-month trend gate + MD"),
            ("trend_vt_ew10__corrlib", "Trend gate + EW risk target"),
        ]:
            selected = earlier.loc[
                earlier.strategy.eq(strategy) & earlier.voltype.eq("sample63")
            ].set_index("split")
            rows.append(
                [
                    title,
                    _number(selected.loc["development", "sharpe"]),
                    _number(selected.loc["validation", "sharpe"]),
                ]
            )
        y = table(c, rows, [264, 130, 130], y, font_size=8.9, row_height=25) - 15
    else:
        y = body(
            "Earlier development-only work examined equal-weight anchoring, equal-risk construction, target smoothing, "
            "a ten-month index trend gate and volatility targeting. The recorded protocol and screening outputs preserve those choices; "
            "this report does not manufacture a new independent test from the same history.",
            y,
        )
    y = body(
        "The trend gates did not improve the earlier development/validation comparisons and were not promoted. "
        "Risk-only calibration and adaptive mixtures were also screened separately; their scripts and results are retained with the research trail. "
        "No favorable recent result is used to replace the declared main construction.",
        y,
        size=9.3,
        leading=13,
    )
    y = heading(c, "What is improved operationally", y)
    for text in [
        "<b>One continuous ledger:</b> report boundaries no longer reset cash, positions or signal-smoothing state. Period statistics rebase measurement, not the portfolio.",
        "<b>Stronger controls:</b> normalized Ledoit-Wolf correlation and a clearly labelled Corrlib/daily ensemble accompany persistence and ordinary historical correlation.",
        "<b>Explicit stability rules:</b> concentration limits, risk budgets, capital anchoring and smoothing are fixed design choices with constraint diagnostics.",
    ]:
        y = body(text, y, size=9.2, leading=13)
    y = callout(
        c,
        "What would be genuinely new evidence?",
        "Freeze one operational rule and compare it on later forecasts or an independently chosen universe that has not been used to revise the design. "
        "A chronological implementation is necessary, but repeated use of exposed history remains exploratory.",
        y,
    )
    finish(y, 7)

    y = page(
        8,
        "Inputs, assumptions and next steps",
        "The forecast is still a correlation forecast. Portfolio behavior also depends on individual volatilities, construction, execution and the return sample.",
    )
    for title, text in [
        (
            "Native inputs",
            "Actual archived corrlib forecasts, subsequent intraday correlation targets for persistence, native CRSP daily total stock returns and historical FF monthly RF. Missing held-stock outcomes are not filled or removed.",
        ),
        (
            "Common volatility",
            "Primary EWMA uses zero-mean squared daily returns, decay 0.94 and 252 past sessions; sample-63 uses centered sample variance. Both annualize by 252. The zero-mean EWMA assumption and responsiveness require validation.",
        ),
        (
            "Correlation controls",
            "Daily Pearson and scaled-identity Ledoit-Wolf correlations use 63 centered past sessions. Every method then receives the same individual volatilities. This is a correlation comparison, not a comparison with Ledoit-Wolf's unmodified full covariance estimator.",
        ),
        (
            "Trading and measurement",
            "Long-only, fully invested risky targets, monthly first-next-close execution, drift and proportional fees. Monthly observed RF is spread retrospectively over sessions for cash accounting and excess Sharpe. No final liquidation is imposed.",
        ),
        (
            "Limits",
            "The fixed 20/8-company survivor samples are not point-in-time S&P 500 portfolios. Daily-close P&L differs from the intraday target. Repeated strategy research, exposed history and upstream model-selection uncertainty prevent a fresh confirmatory performance claim.",
        ),
        (
            "Before scaling",
            "Obtain genuine producer HAR forecasts and resolve missing forecast pairs, pre-entry return histories, membership conventions and exit/delisting settlement. Existing native coverage audits identify those gaps without silently filling or dropping them.",
        ),
    ]:
        y = body(f"<b>{title}</b><br/>{text}", y, size=9.2, leading=12.8)
    y = heading(c, "Research foundations", y)
    for title, url in [
        (
            "DeMiguel et al. (2009): portfolio norm constraints",
            "https://doi.org/10.1287/mnsc.1080.0986",
        ),
        (
            "Maillard, Roncalli and Teiletche (2010): equal risk contributions",
            "https://doi.org/10.3905/jpm.2010.36.4.060",
        ),
        (
            "Ledoit and Wolf (2004): well-conditioned covariance estimation",
            "https://doi.org/10.1016/S0047-259X(03)00096-4",
        ),
    ]:
        y = body(
            f'<a href="{escape(url, quote=True)}" color="#087F8C">{escape(title)}</a>',
            y,
            size=8.8,
            leading=12,
        )
    y = body(
        "These papers motivate the controls. The particular fixed thresholds and this sample's outcomes are this study's choices; "
        "the literature does not guarantee that they outperform here. CSVs and the manifest retain every declared case and source hash.",
        y,
        size=8.7,
        leading=12,
    )
    finish(y, 8)
    c.save()
