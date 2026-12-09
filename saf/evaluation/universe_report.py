"""Eight-page PDF of saved full-universe results, without recomputing the study.

All reported measurements come from the runner's CSVs and manifest. This module
uses the existing report drawing helpers and keeps conditional archive selection,
previously inspected history, and hindsight diagnostics visible to the reader.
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

_MODELS = ["corrlib", "shrinkage", "pca5"]
_NAMES = {
    "corrlib": "Corrlib",
    "shrinkage": "Shrinkage",
    "pca5": "PCA (5)",
    "historical_mean": "Mean premium",
    "buy_and_hold": "Market hold",
    "cash": "Cash",
    "equal_weight": "Equal weight",
    "oracle_correlation": "Oracle corr*",
    "oracle_full_cov": "Oracle covariance*",
}


def _name(value: str) -> str:
    for suffix in ("_ew", "_vw"):
        if value.endswith(suffix):
            return f"{_NAMES.get(value[:-3], value[:-3])} {suffix[1:].upper()}"
    return _NAMES.get(value, value)


def _number(
    value: float, *, percent: bool = False, signed: bool = False, digits=2
) -> str:
    if not np.isfinite(value):
        return "n/a"
    return format(value, f"{'+' if signed else ''}.{digits}{'%' if percent else 'f'}")


def _performance_table(c, scores: pd.DataFrame, y: float) -> float:
    rows = [["Strategy", "Net CAGR", "Ann. vol.", "Sharpe", "Drawdown"]]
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
    return table(c, rows, [164, 90, 90, 70, 110], y, font_size=9, row_height=23)


def _event_count(events: pd.DataFrame, name: str) -> int:
    return int(events["event"].eq(name).sum()) if "event" in events else 0


def _gmv_scorecard(scores: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Require causal methods/controls, while hindsight ledgers may be unavailable."""
    required = [*_MODELS, "equal_weight"]
    optional = ["oracle_correlation", "oracle_full_cov"]
    available = set(scores.strategy)
    if missing := set(required) - available:
        raise ValueError(f"GMV results are missing required causal strategies: {sorted(missing)}")
    order = [name for name in [*required, *optional] if name in available]
    return scores.set_index("strategy").loc[order].reset_index(), [
        name for name in optional if name not in available
    ]


def _hindsight_description(missing: list[str], availability: pd.DataFrame) -> str:
    """Describe absent labels explicitly, without fabricating or carrying oracle holdings."""
    if "oracle_correlation" in missing:
        count = (int(pd.to_numeric(availability.n_missing_labels).gt(0).sum())
                 if not availability.empty and "n_missing_labels" in availability else 0)
        prefix = (f"{count} test month{' has' if count == 1 else 's have'} unknown future labels. "
                  if count else "A complete realized-target ledger was not exported. ")
        correlation = ("Correlation oracle unavailable: " + prefix
                       + "No missing target is filled and no partial oracle holdings are carried. ")
    else:
        correlation = ("Correlation oracle: next-month intraday realized correlations, "
                       "combined with the same past stock volatilities. ")
    covariance = (
        "Full covariance oracle unavailable: no complete hindsight covariance ledger was exported. "
        if "oracle_full_cov" in missing
        else "Full covariance oracle: next month's annualized daily accounting-return covariance, "
             "with terminal proceeds earning cash; no ridge. "
    )
    return correlation + covariance


def build_full_universe_report(input_dir: Path, output_path: Path) -> None:
    """Build eight letter-size pages from ``run_full_universe`` output files.

    ``input_dir`` contains the saved CSV/JSON contract; ``output_path`` is the
    destination PDF. Requires all three declared methods, both scope summaries,
    and the common-period strategy tables. No model, allocation, or score is
    fitted here. A page that would overflow its content area raises an error.
    """
    input_dir, output_path = Path(input_dir), Path(output_path)
    meta = json.loads((input_dir / "manifest.json").read_text())
    cfg = meta["config"]
    shrinkage_description = (
        "Ledoit-Wolf shrinkage toward identity, with the coefficient estimated from the same past-only "
        "standardized, mean-imputed return design"
        if cfg.get("shrinkage") is None
        else f"fixed {cfg['shrinkage']:.0%} shrinkage of the causal standardized-return Gram matrix toward identity"
    )

    def read(name: str, *, optional_empty=False) -> pd.DataFrame:
        try:
            return pd.read_csv(input_dir / f"{name}.csv")
        except pd.errors.EmptyDataError:
            if optional_empty:
                return pd.DataFrame()
            raise

    accuracy = read("accuracy_summary")
    all_accuracy = read("accuracy_summary_all_months")
    monthly = read("monthly_accuracy")
    intervals = read("loss_difference_intervals")
    regressions, premium_scores = read("premium_regressions"), read("premium_scores")
    predictions = read("premium_predictions")
    market_scores, market_daily = read("market_summary"), read("market_daily")
    gmv_scores, gmv_daily = read("gmv_summary"), read("gmv_daily")
    oracle_path = input_dir / "oracle_correlation_availability.csv"
    oracle_availability = pd.read_csv(oracle_path) if oracle_path.exists() else pd.DataFrame()
    coverage, risks = read("universe_coverage"), read("risk_input_diagnostics")
    covariance, certificates = (
        read("covariance_diagnostics"),
        read("optimizer_certificates"),
    )
    source_events = read("source_accounting_events", optional_empty=True)
    portfolio_events = read("portfolio_accounting_events", optional_empty=True)
    if set(accuracy.model) != set(_MODELS) or meta["benchmark"] != "shrinkage":
        raise ValueError(
            "Full-universe PDF requires corrlib, shrinkage, pca5 and shrinkage benchmark."
        )
    accuracy = accuracy.set_index("model").loc[_MODELS].reset_index()
    all_accuracy = all_accuracy.set_index("model").loc[_MODELS].reset_index()
    bank_warning = next(
        (str(value) for value in meta.get("limitations", []) if "SVB" in str(value)),
        "Archive selection is accepted conditionally and is not independently certified point-in-time.",
    )
    history = f"{meta['history_start']} to {meta['history_end']}"
    test = f"{meta['test_start']} to {meta['test_end']}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Full-universe correlation forecast evaluation")
    c.setAuthor("SAF correlation project")

    def page(number, title, subtitle):
        return frame(
            c,
            number,
            title,
            subtitle,
            label="CONDITIONAL ARCHIVE / EXPLORATORY",
            page_count=8,
            kicker="FULL UNIVERSE / FOUR EVALUATIONS",
        )

    def finish(y, number):
        if y < 56:
            raise ValueError(f"Full-universe report page {number} overflows ({y:.1f}).")
        c.showPage()

    def plot(months, series, y, *, height=185, limits=None):
        drawing = chart(
            months, {_name(str(k)): v for k, v in series.items()}, height, limits
        )
        renderPDF.draw(drawing, c, MARGIN, y - drawing.height)
        return y - drawing.height - 12

    # Page 1: scope and limitations precede the numerical results.
    y = page(
        1,
        "Full-universe correlation tests",
        "One saved forecast archive, three correlation methods, four distinct questions. "
        "No fixed 20-stock sample and no downstream filter based on future survival.",
    )
    cards = [
        (
            f"{meta['min_stocks_per_month']}-{meta['max_stocks_per_month']}",
            "STOCKS PER MONTH",
        ),
        (str(meta["n_history_months"]), "MONTHS OF FORECAST HISTORY"),
        (str(meta["n_test_months"]), "COMMON TEST MONTHS"),
    ]
    for index, (value, caption) in enumerate(cards):
        x = MARGIN + index * (WIDTH + 12) / 3
        c.setFillColor(PALE)
        c.roundRect(x, y - 57, (WIDTH - 24) / 3, 57, 5, fill=1, stroke=0)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 23)
        c.drawString(x + 11, y - 28, value)
        c.setFillColor(MUTED)
        c.setFont("Helvetica-Bold", 7.0)
        c.drawString(x + 11, y - 45, caption)
    y -= 72
    y = (
        paragraph(
            c,
            f"<b>Archive history:</b> {history}. <b>Common test:</b> {test}. "
            "Earlier months train the equity-premium regressions; direct accuracy also reports all history.",
            y,
            size=9.6,
            leading=13.4,
        )
        - 14
    )
    y = (
        callout(
            c,
            "Critical limit: conditional archive selection",
            escape(bank_warning)
            + "<br/>The history was previously inspected. These are exploratory results, not a new untouched holdout "
            "or an independently verified point-in-time S&amp;P 500 replication.",
            y,
        )
        - 16
    )
    y = (
        table(
            c,
            [
                ["Test", "Question", "What changes"],
                [
                    "1 / Accuracy",
                    "Does the forecast match next month's realized pair correlation?",
                    "The pair-correlation estimate",
                ],
                [
                    "2 / Equity premium",
                    "Does average predicted correlation help forecast market excess return?",
                    "The regression's correlation predictor",
                ],
                [
                    "3 / Market / cash",
                    "Does that return forecast improve an allocation after costs?",
                    "The ERP forecast; one common rule",
                ],
                [
                    "4 / GMV",
                    "Does the correlation matrix improve portfolio diversification?",
                    "The correlation matrix; common stock volatility",
                ],
            ],
            [101, 234, 189],
            y,
            font_size=8.8,
            row_height=39,
        )
        - 15
    )
    y = paragraph(
        c,
        "<b>Methods:</b> supplied Corrlib; "
        + shrinkage_description
        + "; and PCA with five factors plus a diagonal residual. These are evaluation benchmarks, "
        "not supplied HAR or BLT-lasso forecasts.",
        y,
        size=9.3,
        leading=12.7,
    )
    finish(y, 1)

    # Page 2: raw observed-pair forecast accuracy, with matched monthly loss inference.
    y = page(
        2,
        "1 / Correlation accuracy",
        f"Common-period results: {test}. Every model scores the identical observed target pairs.",
    )
    rows = [["Method", "RMSE", "MAE", "Bias", "R2 vs shrink."]]
    for row in accuracy.itertuples(index=False):
        rows.append(
            [
                _name(row.model),
                f"{row.rmse:.4f}",
                f"{row.mae:.4f}",
                f"{row.bias:+.4f}",
                f"{row.oos_r2_vs_benchmark:+.2%}",
            ]
        )
    y = table(c, rows, [164, 90, 90, 80, 100], y) - 12
    y = (
        paragraph(
            c,
            "Lower RMSE/MAE is better. Bias = forecast minus realization. R2 = 1 - model MSE / shrinkage MSE; "
            "it is not an investment return. Pair losses are averaged within month, then months receive equal weight.",
            y,
            size=9.3,
            leading=12.7,
        )
        - 13
    )
    losses = monthly.pivot(
        index="target_month", columns="model", values="mse"
    ).sort_index()
    smooth = np.sqrt(losses.rolling(6, min_periods=1).mean())
    y = heading(c, "Trailing six-month pair RMSE", y)
    y = plot(smooth.index, {name: smooth[name] for name in _MODELS}, y, height=180)
    rows = [["Method minus shrinkage", "Mean MSE diff.", "95% lower", "95% upper"]]
    for row in intervals.itertuples(index=False):
        rows.append(
            [
                _name(row.model),
                f"{row.mean_mse_difference:+.5f}",
                f"{row.ci_95_low:+.5f}",
                f"{row.ci_95_high:+.5f}",
            ]
        )
    y = table(c, rows, [184, 114, 113, 113], y, row_height=23) - 12
    y = (
        paragraph(
            c,
            f"Negative MSE differences favor the comparison method. Approximate intervals use {int(intervals.block_length_months.iloc[0])}-month "
            f"circular blocks and {int(intervals.bootstrap_repetitions.iloc[0]):,} resamples, after pair aggregation. "
            "Shared-stock pairs are not treated as independent observations. Missing target pairs are never fabricated. "
            "Realized intraday targets are noisy. The trailing daily-close benchmarks and trained Corrlib differ in "
            "sampling frequency, estimation horizon and inputs: this comparison cannot isolate forecasting architecture "
            "or establish superiority to all covariance estimators.",
            y,
            size=9.1,
            leading=12.5,
        )
        - 12
    )
    y = paragraph(
        c,
        "<b>Full-history RMSE (separate scope):</b> "
        + "; ".join(
            f"{_name(row.model)} {row.rmse:.4f}"
            for row in all_accuracy.itertuples(index=False)
        )
        + f". Scope: {history}. Calibration and pair-level diagnostics are saved in CSV. No Sharpe ratio applies to correlation errors.",
        y,
        size=9.1,
        leading=12.5,
    )
    finish(y, 2)

    # Page 3: full-sample association must not be confused with return forecasting.
    y = page(
        3,
        "2 / Equity risk premium",
        "Predict next month's Fama-French market excess return from average forecast correlation. This is a correlation-only adaptation of the paper.",
    )
    y = (
        callout(
            c,
            "Average correlation becomes a return predictor",
            "Next-month excess return = intercept + slope x average predicted correlation. "
            "EW averages pairs equally. VW clips distinct stock caps at the origin's 90th percentile, then normalizes pair-cap products. "
            "Neither aggregation uses the future realized correlation.",
            y,
        )
        - 13
    )
    joined = regressions.merge(premium_scores, on="predictor", validate="one_to_one")
    joined = (
        joined.set_index("predictor")
        .loc[[f"{m}_{w}" for m in _MODELS for w in ["ew", "vw"]]]
        .reset_index()
    )
    rows = [["Predictor", "Slope", "HAC t", "Adj. R2", "OOS R2"]]
    for row in joined.itertuples(index=False):
        rows.append(
            [
                _name(row.predictor),
                f"{row.beta:+.4f}",
                f"{row.hac_t_beta:+.2f}",
                f"{row.adjusted_r2:+.2%}",
                f"{row.oos_r2:+.2%}",
            ]
        )
    y = table(c, rows, [164, 90, 80, 90, 100], y, row_height=22, font_size=8.8) - 12
    y = (
        paragraph(
            c,
            f"<b>Association:</b> slope/HAC t/adjusted R2 use the full history and {int(regressions.hac_lags.iloc[0])} HAC lags. "
            f"<b>Forecasting:</b> at least {cfg['min_train_months']} completed training months, expanding history, annual coefficient refits. "
            "OOS R2 compares forecast MSE with an updating past-mean premium forecast. No macro controls or exact paper-replication claim.",
            y,
            size=9.0,
            leading=12.4,
        )
        - 12
    )
    panel = predictions.pivot(
        index="target_month", columns="predictor", values="predicted_excess_return"
    ).sort_index()
    actual = (
        predictions.groupby("target_month")
        .actual_excess_return.first()
        .reindex(panel.index)
    )
    y = heading(c, "EW forecasts and realized monthly excess return", y)
    y = plot(
        panel.index,
        {
            "Realized excess": actual,
            **{f"{name}_ew": panel[f"{name}_ew"] for name in _MODELS},
        },
        y,
        height=170,
    )
    y = paragraph(
        c,
        "These are return forecasts, not portfolio returns. Their investable allocation test and Sharpe ratios appear on the next page.",
        y,
        size=9.0,
        leading=12.3,
    )
    finish(y, 3)

    # Page 4: common index/cash experiment. Only EW predictors drive this strategy.
    y = page(
        4,
        "3 / Market and cash",
        "Use each EW equity-premium forecast with the same allocation rule. The traded return proxy is CRSP's S&P 500-universe value-weighted index, not SPY.",
    )
    y = (
        callout(
            c,
            "One fixed allocation rule for every model",
            f"Market weight = clip(predicted monthly excess return / ({cfg['risk_aversion']:g} x monthly market variance), 0, 1). "
            f"Variance = 21 x sample variance of {cfg['lookback']} past daily index returns. "
            "The balance earns cash RF. The historical-mean forecast uses the identical rule.",
            y,
        )
        - 13
    )
    order = [f"{name}_ew" for name in _MODELS] + [
        "historical_mean",
        "buy_and_hold",
        "cash",
    ]
    market_scores = market_scores.set_index("strategy").loc[order].reset_index()
    y = _performance_table(c, market_scores, y) - 13
    y = heading(c, "Net wealth, initial capital = 1", y)
    wealth = _wealth(market_daily)
    y = plot(wealth.index, {name: wealth[name] for name in order}, y, height=185)
    y = paragraph(
        c,
        f"Month-end signal; trade at the first next-month close; new holdings earn returns after that close. "
        f"Charge {cfg['cost_bps']:g} bps per actual dollar bought/sold, including entry. Holdings drift; no final liquidation. "
        "RF is observed French monthly RF compounded equally across that month's sessions for realized accounting. "
        "Sharpe uses daily net excess returns and sqrt(252); cash Sharpe is undefined when excess volatility is zero. "
        "Index execution, constant linear fees and monthly RF spreading are approximations.",
        y,
        size=9.0,
        leading=12.4,
    )
    finish(y, 4)

    # Page 5: portfolio comparison, without implying oracle Sharpe is a bound.
    y = page(
        5,
        "4 / Minimum variance portfolios",
        "No stock-return or momentum signal: minimize predicted portfolio variance using each month's complete archived security universe.",
    )
    gmv_scores, missing_oracles = _gmv_scorecard(gmv_scores)
    y = _performance_table(c, gmv_scores, y) - 12
    y = (
        paragraph(
            c,
            f"Covariance = common past-volatility diagonal x correlation x same diagonal. "
            f"Long-only, sum of weights = 1, maximum stock weight {cfg['max_weight']:.0%}. "
            "The same monthly universe, execution, fees and accounting apply to all methods. Risk reduction is the central GMV outcome; higher return is not guaranteed.",
            y,
            size=9.2,
            leading=12.7,
        )
        - 11
    )
    y = heading(c, "Net wealth of causal methods and equal weight", y)
    wealth = _wealth(gmv_daily)
    y = plot(
        wealth.index,
        {name: wealth[name] for name in _MODELS + ["equal_weight"]},
        y,
        height=180,
    )
    y = callout(
        c,
        "* Hindsight diagnostics; unavailable targets stay missing",
        _hindsight_description(missing_oracles, oracle_availability)
        + "One month of sessions can make the future sample covariance singular and permit overfitting. "
        "Hindsight portfolios are not tradable or upper bounds on Sharpe/returns; intraday correlation is not perfect daily-risk information. "
        "Displayed diagnostics retain the common constraints and trading costs.",
        y,
    )
    finish(y, 5)

    # Page 6: data coverage, fallback counts, and source accounting.
    y = page(
        6,
        "Coverage and fallback audit",
        "Keep short-history and exiting securities; record estimation priors and accounting exceptions. Do not silently replace a missing pair or future return with zero.",
    )
    coverage = coverage.sort_values("target_month")
    y = heading(c, "Number of securities in each native monthly archive", y)
    lo, hi = float(coverage.n_assets.min()), float(coverage.n_assets.max())
    y = plot(
        coverage.target_month,
        {"Archived securities": coverage.n_assets},
        y,
        height=155,
        limits=(lo - 2, hi + 2),
    )
    test_months = set(monthly.target_month.astype(str))
    test_coverage = coverage[coverage.target_month.astype(str).isin(test_months)]
    rows = [
        ["Audit measurement", "Saved count / value"],
        [
            "Observed pair-months scored per method: full history",
            f"{int(all_accuracy.n_pair_months.iloc[0]):,}",
        ],
        [
            "Observed pair-months scored per method: common test",
            f"{int(accuracy.n_pair_months.iloc[0]):,}",
        ],
        [
            "Absent pairs: full history / common test (matrix fills only)",
            f"{int(coverage.missing_pairs_filled_only_for_portfolios.sum()):,} / {int(test_coverage.missing_pairs_filled_only_for_portfolios.sum()):,}",
        ],
        [
            "Short-history stock-months: fewer than full lookback",
            f"{int(coverage.stocks_with_short_window.sum()):,}",
        ],
        [
            "Stock-months using median variance prior",
            f"{int(risks.variance_prior_used.astype(str).str.lower().eq('true').sum()):,}",
        ],
        [
            "Verified cumulative-return bridge cells",
            f"{_event_count(source_events, 'verified_cumulative_return_bridge'):,}",
        ],
        [
            "Verified terminal CIZ source events",
            f"{_event_count(source_events, 'verified_terminal_ciz_return'):,}",
        ],
        [
            "Portfolio terminal-return then cash events (all strategies)",
            f"{_event_count(portfolio_events, 'included_terminal_return_then_cash'):,}",
        ],
        [
            "Execution target weight reserved as cash events",
            f"{_event_count(portfolio_events, 'unavailable_execution_weight_reserved_as_cash'):,}",
        ],
    ]
    y = table(c, rows, [370, 154], y, row_height=22, font_size=8.6) - 13
    y = (
        paragraph(
            c,
            "<b>Valuation policy:</b> verified isolated gaps use carry-forward valuation only when a later cumulative return "
            "and monthly source return reconcile; raw signal returns remain missing. Include each confirmed CIZ terminal return once, "
            "then cash; never add the delisting return twice. Unexplained held-return gaps stop the run.",
            y,
            size=9.1,
            leading=12.5,
        )
        - 12
    )
    y = paragraph(
        c,
        "<b>Remaining selection issue:</b> " + escape(bank_warning),
        y,
        size=9.1,
        leading=12.5,
    )
    finish(y, 6)

    # Page 7: concrete shared assumptions, not an implied production specification.
    y = page(
        7,
        "Assumptions to keep visible",
        "These choices make the experiment reproducible. They are initial research assumptions to review before claiming implementable investment results.",
    )
    rows = [
        ["Choice", "Current implementation / implication"],
        [
            "Causal benchmark history",
            f"Latest {cfg['lookback']} sessions through origin month-end. Available observations are demeaned and normalized; missing centered values are zero only in the PSD estimation design.",
        ],
        [
            "Benchmark definitions",
            shrinkage_description.capitalize()
            + f". PCA {cfg['pca_factors']} factors plus diagonal residual. Short/constant histories use an independent-correlation prior.",
        ],
        [
            "Stock volatility",
            f"Sample variance in the same past window; at least {cfg['min_variance_observations']} observations and positive variance, else median of adequate origin stocks. Annualize by 252; same vector for every model.",
        ],
        [
            "Missing pairs / matrix repair",
            "Accuracy scores original observed pairs. Only portfolio matrices fill absent cells from causal shrinkage. Correlation repair precedes optimization; correction sizes are saved. Full-covariance oracle keeps raw future covariance.",
        ],
        [
            "ERP forecasts / market basis",
            "French mktrf is already a decimal excess return; RF is not a constant. Annual OLS refit, expanding completed history, correlation only. Trading uses a different CRSP S&P-universe index proxy.",
        ],
        [
            "Trading / cash",
            f"Next-session close; {cfg['cost_bps']:g} bps linear fees on actual trades. No forced final liquidation. Monthly RF is spread retrospectively for realized cash accounting. Merger consideration liquidated at CRSP's final marked value.",
        ],
        [
            "Sharpe / annualization",
            "Sharpe = mean daily net excess / sample standard deviation x sqrt(252). Annual volatility uses daily net returns x sqrt(252). CAGR uses compounded net wealth and calendar months / 12.",
        ],
    ]
    y = table(c, rows, [132, 392], y, font_size=8.8, row_height=42) - 15
    # Certificates are evidence of the numerical solve, not of the forecasting model.
    kkt_column = (
        "normalized_kkt_gap" if "normalized_kkt_gap" in certificates else "kkt_gap"
    )
    certificate_text = (
        f"<b>Optimizer evidence:</b> {len(certificates):,} saved solve certificates. "
        f"Maximum {escape(kkt_column)}: {certificates[kkt_column].max():.3g}. "
        if kkt_column in certificates
        else f"<b>Optimizer evidence:</b> {len(certificates):,} saved solve certificates with feasibility/optimality diagnostics. "
    )
    repaired = covariance.loc[covariance.model.isin(_MODELS)]
    certificate_text += (
        "Largest causal correlation repair (Frobenius norm): "
        f"{repaired.correlation_psd_correction_frobenius.max():.4g}. "
        "A certified solve establishes numerical optimization, not predictive validity."
    )
    y = paragraph(c, certificate_text, y, size=9.2, leading=12.7) - 14
    y = callout(
        c,
        "What would improve the research design",
        "Validate upstream universe and forecast availability against point-in-time membership; obtain a genuinely future evaluation period; "
        "align intraday targets and benchmark sampling; test documented volatility/cost assumptions; and add the paper's controls if exact replication is intended. "
        "Do not select a strategy on this inspected history and relabel it an independent holdout.",
        y,
    )
    finish(y, 7)

    # Page 8: handoff and reproducibility, with numerical evidence kept in the CSVs.
    y = page(
        8,
        "Inputs, outputs and rerunning",
        "The upstream team supplies correlation forecasts. This evaluation validates, compares and reports them; it does not train or retune corrlib.",
    )
    y = (
        table(
            c,
            [
                ["Section", "Inputs", "Main saved outputs"],
                [
                    "1 / Accuracy",
                    "month, target_month, PERMNO i/j, target, corrlib; past daily returns for benchmarks",
                    "accuracy_summary.csv; monthly_accuracy.csv; full-history variants; pair/calibration CSVs; loss_difference_intervals.csv",
                ],
                [
                    "2 / Equity premium",
                    "Pair forecasts, origin cap_i/cap_j, monthly French mktrf/rf in decimals",
                    "monthly_dataset.csv; premium_regressions.csv; premium_predictions.csv; premium_scores.csv",
                ],
                [
                    "3 / Market / cash",
                    "EW ERP forecasts, native daily index proxy, monthly RF",
                    "market_decisions.csv; market_daily.csv; market_summary.csv",
                ],
                [
                    "4 / GMV",
                    "All monthly stock IDs, forecast matrices, causal stock volatility, realized accounting returns",
                    "gmv_targets.csv; gmv_daily.csv; gmv_summary.csv; covariance_diagnostics.csv; optimizer_certificates.csv",
                ],
            ],
            [83, 202, 239],
            y,
            font_size=8.6,
            row_height=51,
        )
        - 16
    )
    y = heading(c, "Run the full archived universe", y)
    y = (
        callout(
            c,
            "One command; use a fresh output folder",
            '<font name="Courier" size="8.2">python analysis/run_full_universe_evaluation.py<br/>'
            "  --predictions /path/to/predictions<br/>"
            "  --crsp-dir /path/to/native/crsp<br/>"
            "  --ff-monthly /path/to/ff_factors_monthly.parquet<br/>"
            "  --out /path/to/new_results<br/>"
            "  --pdf /path/to/results.pdf</font>",
            y,
        )
        - 16
    )
    y = (
        paragraph(
            c,
            "<b>What changes for 500 stocks?</b> No hard-coded stock-count edit: every month uses all native IDs. "
            "Stream observed pairs, form full monthly matrices, and use the scalable certified GMV solver. "
            "A factor model is an included benchmark, not a requirement to discard names or restrict the optimization.",
            y,
            size=9.3,
            leading=12.8,
        )
        - 13
    )
    y = paragraph(
        c,
        "<b>Audit trail:</b> universe_coverage.csv, risk_input_diagnostics.csv, source_accounting_events.csv, "
        "portfolio_accounting_events.csv and manifest.json record coverage, fallbacks, corporate events, "
        "configuration and source/code hashes. Keep them with the report.<br/>"
        "<b>Detailed integration specification:</b> docs/EVALUATION_FULL_UNIVERSE_SPEC.md.<br/>"
        f"<b>Run revision:</b> {escape(str(meta.get('git_revision', 'not recorded'))[:12])}; "
        f"working-copy changes recorded: {escape(str(meta.get('uncommitted_changes', 'not recorded')))}.",
        y,
        size=9.1,
        leading=12.6,
    )
    finish(y, 8)
    c.save()
