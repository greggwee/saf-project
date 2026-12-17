"""Group-facing research audit from saved estimates, ledgers and diagnostics.

This report performs no model fitting, holding selection or parameter search.
Displayed numbers are saved outputs or transparent summaries of saved ledgers.
Numerical reproducibility is kept separate from unresolved upstream timing.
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
    callout,
    chart,
    frame,
    heading,
    paragraph,
    table,
)

MODELS = ("corrlib", "shrinkage", "pca5", "intraday_persistence")
FAMILIES = ("gmv", "maxdiv", "erc", "momentum_vol10", "timing")
NEW_FAMILIES = ("maxdiv", "erc", "momentum_vol10")
METHODS = {
    "corrlib": "Corrlib",
    "shrinkage": "LW shrinkage",
    "pca5": "PCA5",
    "intraday_persistence": "Prior intraday",
}
RULES = {
    "gmv": "Minimum variance",
    "maxdiv": "Maximum diversification",
    "erc": "Equal risk contribution",
    "momentum_vol10": "Momentum / risk control",
    "timing": "ERP / market-cash",
}
CONTROLS = {
    "equal_weight": "Equal-weight stocks",
    "fixed_momentum": "Fully invested momentum",
    "market_hold": "Index hold",
    "cash": "Cash",
    "timing_mean": "Historical-mean ERP rule",
}


def _number(value, *, percent=False, digits=3, signed=False):
    value = float(value)
    if not np.isfinite(value):
        return "n/a"
    return format(value, f"{'+' if signed else ''}.{digits}{'%' if percent else 'f'}")


def _interval(low, high, *, percent=False, digits=3):
    return f"[{_number(low, percent=percent, digits=digits, signed=True)}, {_number(high, percent=percent, digits=digits, signed=True)}]"


def _p(value):
    return (
        "n/a"
        if not np.isfinite(value)
        else ("<0.001" if value < 0.001 else f"{value:.3f}")
    )


def _predictor(value):
    model, weighting = str(value).rsplit("_", 1)
    return f"{METHODS.get(model, model)} {weighting.upper()}"


def _portfolio_risk(daily, strategy, target):
    selected = daily.loc[daily.strategy.eq(strategy)].copy()
    if selected.empty:
        raise ValueError(f"No saved daily ledger for {strategy}.")
    selected["date"] = pd.to_datetime(selected.date)
    if selected.date.duplicated().any():
        raise ValueError("Report risk diagnostics require unique strategy dates.")
    returns = selected.net_return.astype(float)
    monthly = returns.groupby(selected.date.dt.to_period("M")).std(ddof=1) * np.sqrt(
        252
    )
    error = monthly - target
    return (
        float(returns.std(ddof=1) * np.sqrt(252)),
        float(error.abs().mean()),
        float(np.sqrt(np.mean(error**2))),
    )


def build_research_audit_report(input_dir: Path, output_path: Path) -> None:
    """Create fourteen pages covering methods, limitations and producer context.

    ``input_dir`` is the research-audit runner's CSV/JSON directory. Methods and
    portfolio families must have complete matched coverage. Optional metadata
    adds test counts; none is inferred from a favorable result. Measured returns,
    confidence bounds and factor coefficients are never hard-coded in the report.
    """
    input_dir, output_path = Path(input_dir), Path(output_path)
    meta = json.loads((input_dir / "manifest.json").read_text())
    cfg = meta.get("config", {})

    def read(name):
        return pd.read_csv(input_dir / f"{name}.csv")

    accuracy, all_accuracy = (
        read("accuracy_summary"),
        read("accuracy_summary_all_months"),
    )
    accuracy_ci = read("accuracy_loss_intervals_vs_intraday")
    premium, regressions = read("premium_scores"), read("premium_regressions")
    erp_pair, erp_mean = (
        read("erp_pairwise_inference"),
        read("erp_mean_benchmark_inference"),
    )
    performance, daily = read("performance_summary_all"), read("primary_daily_combined")
    costs, cost_diff = read("cost_sensitivity"), read("cost_pairwise_differences")
    persistence = read("persistence_coverage")
    factors, coefficients = read("factor_summary"), read("factor_coefficients")
    periods, leaveouts = (
        read("fixed_period_stability"),
        read("leave_one_year_out_comparisons"),
    )
    blocks, basket = read("bootstrap_block_sensitivity"), read("risk_basket_summary")
    producer_summary = read("producer_loss_summary")
    producer_intervals = read("producer_loss_intervals")
    producer_reconciliation = read("producer_loss_reconciliation")
    producer_r2 = read("producer_reported_r2_reconciliation")
    if set(accuracy.model) != set(MODELS) or accuracy.model.duplicated().any():
        raise ValueError("Audit report requires all four unique correlation methods.")
    expected = {f"{family}__{model}" for family in FAMILIES for model in MODELS}
    if (
        not expected.issubset(set(performance.strategy))
        or performance.strategy.duplicated().any()
    ):
        raise ValueError(
            "Keep all five portfolio families and all four methods in the report."
        )
    acc = accuracy.set_index("model")
    scores = performance.set_index("strategy")
    erp = premium.set_index("predictor")
    mean_test = erp_mean.set_index("predictor")
    reg = regressions.set_index("predictor")
    test_start = str(
        meta.get("test_start", pd.to_datetime(daily.date).min().to_period("M"))
    )
    test_end = str(
        meta.get("test_end", pd.to_datetime(daily.date).max().to_period("M"))
    )
    n_months = int(
        meta.get("n_test_months", meta.get("n_months", accuracy.n_months.iloc[0]))
    )
    coverage_months = pd.PeriodIndex(persistence.target_month, freq="M")
    common_coverage = persistence.loc[
        (coverage_months >= pd.Period(test_start))
        & (coverage_months <= pd.Period(test_end))
    ]
    min_names = int(common_coverage.n_assets.min())
    max_names = int(common_coverage.n_assets.max())
    cost_primary = float(cfg.get("cost_bps", cfg.get("primary_cost_bps", 5)))
    target = float(cfg.get("target_volatility", 0.10))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle("Correlation research audit and robustness pack")
    c.setAuthor("SAF correlation project")
    stamp = (
        "SIMULATED LAYOUT QA"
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
            page_count=14,
            kicker="RESEARCH AUDIT / FULL FORECAST UNIVERSE",
        )

    def finish(y, number):
        if y < 55:
            raise ValueError(f"Research audit page {number} overflows ({y:.1f}).")
        c.showPage()

    def text(body, y, *, size=9.2, leading=12.6):
        return paragraph(c, body, y, size=size, leading=leading) - 11

    def box(title, body, y):
        return callout(c, title, body, y) - 13

    def tab(rows, widths, y, *, size=8.5, height=21):
        return table(c, rows, widths, y, font_size=size, row_height=height) - 12

    def plot(months, series, y, *, height=180):
        drawing = chart(months, series, height)
        renderPDF.draw(drawing, c, MARGIN, y - drawing.height)
        return y - drawing.height - 13

    # 1: readable summary before technical inference or source details.
    y = page(
        1,
        "Research audit and findings",
        f"{test_start} to {test_end} / every security in the supplied monthly forecast archive.",
    )
    cards = [
        (f"{min_names}-{max_names}", "STOCKS PER MONTH"),
        (str(n_months), "COMMON TEST MONTHS"),
        ("4 / 5", "METHODS / PORTFOLIO RULES"),
    ]
    for i, (value, caption) in enumerate(cards):
        x = MARGIN + i * (WIDTH + 12) / 3
        c.setFillColor(PALE)
        c.roundRect(x, y - 56, (WIDTH - 24) / 3, 56, 5, fill=1, stroke=0)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 22)
        c.drawString(x + 10, y - 27, value)
        c.setFillColor(MUTED)
        c.setFont("Helvetica-Bold", 7)
        c.drawString(x + 10, y - 44, caption)
    y -= 71
    y = box(
        "What this research asks",
        "Does Corrlib forecast next month's stock relationships more accurately, and does that information help a specified investment rule? Forecast accuracy, expected-market-return prediction and actual portfolio performance are separate tests.",
        y,
    )
    rows = [["Method", "Pair RMSE", "ERP EW R2", "Momentum / risk Sharpe"]]
    for model in MODELS:
        rows.append(
            [
                METHODS[model],
                _number(acc.loc[model, "rmse"], digits=4),
                _number(erp.loc[f"{model}_ew", "oos_r2"], percent=True, digits=2),
                _number(scores.loc[f"momentum_vol10__{model}", "sharpe"]),
            ]
        )
    y = tab(rows, [164, 95, 105, 160], y, size=9)
    gain = 1 - acc.loc["corrlib", "mse"] / acc.loc["intraday_persistence", "mse"]
    direction = "lower" if gain >= 0 else "higher"
    y = text(
        f"<b>New frequency-matched check:</b> Corrlib's pair MSE is {abs(gain):.2%} {direction} than previous-month realized intraday correlation with explicit LW gap fills. This benchmark is closer to the target's measurement frequency than the daily-close alternatives.",
        y,
    )
    y = box(
        "The conclusion has a condition",
        "The arithmetic can be reproduced and audited. That does not establish a complete point-in-time S&amp;P 500 trading test: supplied archive eligibility and upstream publication timing remain unresolved. Results must retain this condition, including unfavorable portfolio comparisons.",
        y,
    )
    y = text(
        "These added checks are post-result diagnostics; original primary settings/results are retained. The four methods above are rescored on identical observed pairs. Producer HAR/BLT aggregate results are also available, with common pair support unverified: see pages 13-14. Page 12 lists the upstream handoff.",
        y,
    )
    finish(y, 1)

    # 2: a group can understand the design without reading a formula.
    y = page(
        2,
        "How to read the evidence",
        "A strong research result is a reproducible comparison with a clear scope, rather than a winning historical chart alone.",
    )
    y = tab(
        [
            ["Question", "What is held fixed", "What changes"],
            [
                "Pair forecast accuracy",
                "Same observed pairs and target months",
                "The correlation forecast",
            ],
            [
                "Equity premium",
                "Market/RF outcome and historical training rule",
                "Average predicted correlation",
            ],
            [
                "Stock allocation rules",
                "Stock universe, volatility, constraints, costs",
                "Correlation-dependent weights",
            ],
            [
                "Momentum risk control",
                "The exact same momentum stock basket",
                "Its stock/cash exposure",
            ],
            [
                "ERP market/cash",
                "Index proxy, allocation rule and costs",
                "The ERP return forecast",
            ],
        ],
        [136, 217, 171],
        y,
        size=9,
        height=31,
    )
    y = heading(c, "Three different quality gates", y)
    y = text(
        "<b>1 / Numerical correctness.</b> Check identical dates and RF, source stock IDs, lagged signals, feasible optimizer weights, actual-dollar fees, NAV compounding and terminal settlements. Retain the source hashes and executed code revision.",
        y,
    )
    y = text(
        "<b>2 / Statistical evidence.</b> Compare methods within the same rule; report paired intervals, all declared benchmarks, dependency-block sensitivity and unfavorable years. The four rescored methods share observed pairs; separate producer aggregates do not independently establish a common pair mask. A small historical edge is not automatically precise.",
        y,
    )
    y = text(
        "<b>3 / Data causality.</b> Verify that the inference universe, feature aggregates and trained inputs were knowable at the origin. Downstream timing tests cannot certify a forecast file whose upstream construction is unresolved.",
        y,
    )
    y = box(
        "A defensible group conclusion",
        "State the strategy, benchmark, period, costs, uncertainty and archive condition. Do not turn the best family, best year or best fee assumption into a general claim that the correlation method is universally best. All history here has already been inspected.",
        y,
    )
    finish(y, 2)

    # 3: adaptation and source timing are material research design, not footnotes.
    y = page(
        3,
        "Paper alignment and timing",
        "This is an audited correlation-based adaptation and economic-use study, not a claim of exact paper replication.",
    )
    y = tab(
        [
            ["Component", "Implemented convention", "Interpretation"],
            [
                "Correlation inputs",
                "Supplied Corrlib; daily LW/PCA; prior intraday labels",
                "Different information sets remain explicit",
            ],
            [
                "ERP aggregation",
                "EW plus stock-cap-product VW, caps clipped at stock-level 90th percentile",
                "Origin-known inputs; no invented cap history",
            ],
            [
                "ERP forecast",
                "At least 60 earlier outcomes; annual coefficient refit; monthly-updated mean",
                "Paper initially uses ten years; annual expansion is retained",
            ],
            [
                "Market and RF",
                "Native decimal FF excess market/RF; separate CRSP S&P-universe total-return proxy for trading",
                "No second percent conversion or RF subtraction",
            ],
            [
                "Paper coverage",
                "Correlation-only regressions and a different available sample",
                "Eight macro controls absent; HAC6 is our explicit choice",
            ],
            [
                "Stock variance",
                "Common trailing daily-close sample variance and short-history prior",
                "The paper's HAR variance forecasts are not implemented",
            ],
            [
                "GMV and utility",
                "Long-only, capital-capped allocation with delayed execution and fees",
                "Paper inverse/beta-neutral and utility exercises are not replicated",
            ],
        ],
        [112, 255, 157],
        y,
        size=8.5,
        height=32,
    )
    y = heading(c, "Historical source concern: future target availability", y)
    y = text(
        "The audited legacy source revision contained a path that removed pairs when the forward target was missing and used those rows for market-level inputs. A training-label mask is appropriate for fitting; it must not define origin forecast eligibility or predictor aggregates. The repaired builder separates these policies, but changing code does not repair earlier downloaded forecasts: affected inputs and fitted forecasts must be rebuilt, traced and independently validated.",
        y,
    )
    y = box(
        "Original archive symptom, unresolved producer attribution",
        "The original supplied archive omitted SVB and Signature from March 2023 coverage before their failures. That historical finding must not be automatically assigned to a replacement archive: use its computed membership audit. The original producer revision and exact export path were not independently proven. Restoring omitted names also requires verified realized terminal/settlement returns.",
        y,
    )
    y = text(
        "The first-next-session-close convention provides processing time for finalized origin information; it does not repair future-based eligibility. Paper source: Bollerslev, Li and Tang, Sections 5.2-5.4, printed pages 13-16. The separate methods audit provides the exact mapping and source locations.",
        y,
    )
    finish(y, 3)

    # 4: retain every accuracy method, including a stronger/more comparable baseline.
    y = page(
        4,
        "Correlation forecast accuracy",
        "Identical observed unordered pairs; raw supplied forecasts, without portfolio PSD repair affecting the accuracy score.",
    )
    rows = [["Method", "RMSE", "MAE", "Bias", "MSE gain vs prior intraday"]]
    for model in MODELS:
        row = acc.loc[model]
        rows.append(
            [
                METHODS[model],
                _number(row.rmse, digits=4),
                _number(row.mae, digits=4),
                _number(row.bias, digits=4, signed=True),
                _number(
                    1 - row.mse / acc.loc["intraday_persistence", "mse"],
                    percent=True,
                    signed=True,
                    digits=2,
                ),
            ]
        )
    y = tab(rows, [156, 75, 75, 85, 133], y, size=9)
    y = text(
        "Lower error is better. Bias is forecast minus realization. Pair losses are averaged within month and then months receive equal weight. Relative loss improvement is a forecast statistic, not an investment return.",
        y,
    )
    rows = [["Model minus prior intraday", "Mean MSE difference", "95% block interval"]]
    for row in accuracy_ci.itertuples(index=False):
        rows.append(
            [
                METHODS.get(row.model, row.model),
                f"{row.mean_mse_difference:+.5f}",
                _interval(row.ci_95_low, row.ci_95_high, digits=5),
            ]
        )
    y = tab(rows, [182, 147, 195], y)
    y = text(
        "Negative loss differences favor the comparison model. Month-block intervals preserve paired market regimes after aggregating shared-stock pair errors; the millions of pair observations are not treated as independent samples.",
        y,
    )
    if "target_month" in persistence:
        coverage = persistence.copy()
        coverage["target_month"] = pd.PeriodIndex(coverage.target_month, freq="M")
        common = coverage.loc[
            coverage.target_month.between(pd.Period(test_start), pd.Period(test_end))
        ]
        fraction = (
            common.observed_pair_lw_fallbacks.sum() / common.n_observed_pairs.sum()
        )
        y = box(
            "What prior intraday persistence actually uses",
            f"Copy the latest completed month's realized intraday pair estimate. Keep the current forecast universe. Missing prior pairs use the causal LW estimate; current matrix holes use the same fill policy as the other models. In the common test, {fraction:.2%} of scored pair forecasts require this fill. The first archive month has no predecessor and is separately identified as warm-up fallback.",
            y,
        )
    full = all_accuracy.set_index("model")
    y = text(
        "<b>Full archive RMSE (including the flagged first-month fallback):</b> "
        + "; ".join(
            f"{METHODS[m]} {_number(full.loc[m, 'rmse'], digits=4)}" for m in MODELS
        )
        + ". Daily-close and intraday methods still differ in horizon and inputs; this diagnostic does not substitute for missing archived HAR/BLT-lasso predictions.",
        y,
    )
    finish(y, 4)

    # 5: separate regression t statistics from forecast-loss inference.
    y = page(
        5,
        "Equity-premium prediction",
        "Average forecast correlation predicts next month's FF market excess return. R2 is relative to the prevailing historical-average premium.",
    )
    rows = [
        [
            "Predictor",
            "Full-sample beta",
            "HAC t",
            "OOS R2",
            "OOS loss gain vs mean: 95% block CI",
        ]
    ]
    for weighting in ("ew", "vw"):
        for model in MODELS:
            name = f"{model}_{weighting}"
            rr, mm = reg.loc[name], mean_test.loc[name]
            rows.append(
                [
                    _predictor(name),
                    _number(rr.beta, digits=3, signed=True),
                    _number(rr.hac_t_beta, digits=2),
                    _number(
                        erp.loc[name, "oos_r2"], percent=True, digits=2, signed=True
                    ),
                    f"[{mm.block_ci_95_low:+.2e}, {mm.block_ci_95_high:+.2e}]",
                ]
            )
    y = tab(rows, [144, 77, 51, 69, 183], y, size=8.2)
    y = text(
        "EW is the original primary weighting; VW remains a robustness output. Full-sample beta/HAC t describe an association. The OOS columns use predictions formed from earlier outcomes, with annual coefficient refitting; they are different evidence.",
        y,
        size=8.9,
        leading=12,
    )
    rows = [
        [
            "Corrlib versus",
            "Weight",
            "Relative MSPE gain",
            "Holm two-sided p",
            "95% paired block loss-gain CI",
        ]
    ]
    for row in erp_pair.itertuples(index=False):
        rows.append(
            [
                METHODS.get(row.benchmark, row.benchmark),
                row.weighting.upper(),
                _number(
                    row.relative_mspe_improvement, percent=True, digits=2, signed=True
                ),
                _p(row.holm_p_equal_accuracy),
                f"[{row.block_ci_95_low:+.2e}, {row.block_ci_95_high:+.2e}]",
            ]
        )
    y = tab(rows, [132, 48, 100, 92, 152], y, size=8.1, height=20)
    y = text(
        "Positive loss gain means Corrlib has lower forecast MSPE. Two-sided normal HAC6 p-values are Holm-adjusted across the six EW/VW comparisons; paired block intervals are approximate. These are forecast-loss diagnostics, not slope-significance or a claimed reproduction of the paper's finite-sample DM/Clark-West implementation.",
        y,
        size=8.6,
        leading=11.7,
    )
    finish(y, 5)

    # 6: every investment rule and every method stay visible.
    y = page(
        6,
        "Economic use: five fixed rules",
        f"Daily net excess Sharpe / common {n_months}-month period / primary cost {cost_primary:g} bps per actual dollar traded.",
    )
    rows = [["Investment rule", *[METHODS[m] for m in MODELS]]]
    for family in FAMILIES:
        rows.append(
            [
                RULES[family],
                *[_number(scores.loc[f"{family}__{m}", "sharpe"]) for m in MODELS],
            ]
        )
    y = tab(rows, [184, 85, 85, 85, 85], y, size=8.7, height=26)
    y = text(
        "Compare columns within a row. Comparing rows changes the investment objective, return signal or risk level. GMV minimizes predicted variance; maximum diversification changes the stock mix; ERC spreads forecast risk; momentum scales one common stock basket; timing uses the ERP forecast to hold the index or cash.",
        y,
    )
    rows = [["Common reference", "Net CAGR", "Ann. vol.", "Sharpe", "Drawdown"]]
    for name, label in CONTROLS.items():
        if name in scores.index:
            row = scores.loc[name]
            rows.append(
                [
                    label,
                    _number(row.net_cagr, percent=True, digits=2),
                    _number(row.annual_volatility, percent=True, digits=2),
                    _number(row.sharpe),
                    _number(row.max_drawdown, percent=True, digits=2),
                ]
            )
    y = tab(rows, [184, 90, 90, 70, 90], y)
    y = box(
        "What a higher number can establish",
        "A higher point estimate shows a historical advantage for that method inside that specified rule. Uncertainty, costs, controls and sample selection still matter. Hindsight oracles are separate debugging diagnostics and are not treated as tradable competitors in this scorecard.",
        y,
    )
    finish(y, 6)

    # 7: fixed holdings and cost stress, with no winning fee level selected.
    y = page(
        7,
        "Transaction-cost sensitivity",
        "Reprice the same predetermined signals and holdings rules at 0, 5, 10 and 25 bps. The original primary remains 5 bps.",
    )
    if not {0, 5, 10, 25}.issubset(set(costs.cost_bps)):
        raise ValueError("Keep all four declared cost levels.")
    rows = [["Rule", "bps", "Corrlib", "LW", "PCA5", "Prior intraday"]]
    for family in FAMILIES:
        for fee in (0, 5, 10, 25):
            part = costs.loc[costs.cost_bps.eq(fee)].set_index("strategy")
            rows.append(
                [
                    RULES[family],
                    str(fee),
                    *[_number(part.loc[f"{family}__{m}", "sharpe"]) for m in MODELS],
                ]
            )
    y = tab(rows, [145, 35, 86, 86, 86, 86], y, size=8.1, height=20)
    y = text(
        "Cells are net excess Sharpe. Fees apply to dollars actually bought and sold after portfolio drift, including initial entry; no final liquidation is charged. Signals, stock membership, forecast matrices and capital caps do not change across fee levels. The grid is a stress diagnostic, not a selection score or a complete spread/market-impact/capacity model.",
        y,
        size=8.6,
        leading=11.7,
    )
    if {"family", "benchmark", "cost_bps", "sharpe_difference"}.issubset(cost_diff):
        for row in cost_diff.itertuples(index=False):
            candidate = costs.loc[
                (costs.strategy == f"{row.family}__corrlib")
                & costs.cost_bps.eq(row.cost_bps),
                "sharpe",
            ]
            reference = costs.loc[
                (costs.strategy == f"{row.family}__{row.benchmark}")
                & costs.cost_bps.eq(row.cost_bps),
                "sharpe",
            ]
            if (
                len(candidate) != 1
                or len(reference) != 1
                or not np.isclose(
                    candidate.iloc[0] - reference.iloc[0],
                    row.sharpe_difference,
                    rtol=0,
                    atol=1e-10,
                )
            ):
                raise ValueError(
                    "Cost comparison differences do not reconcile with saved summaries."
                )
    finish(y, 7)

    # 8: all active comparisons, not selected significant alphas.
    y = page(
        8,
        "Factor exposure and active alpha",
        "Retrospective monthly regressions on market, size, value and momentum factors, with HAC6 intervals.",
    )
    active = factors.loc[factors.kind.eq("active")]
    rows = [
        [
            "Corrlib strategy",
            "Versus",
            "Ann. alpha",
            "95% alpha interval",
            "Market beta difference",
        ]
    ]
    for family in FAMILIES:
        for model in MODELS[1:]:
            selected = active.loc[
                active.family.eq(family) & active.benchmark.eq(f"{family}__{model}")
            ]
            if len(selected) != 1:
                raise ValueError(
                    f"Missing or duplicate active factor comparison {family}/{model}."
                )
            row = selected.iloc[0]
            rows.append(
                [
                    RULES[family],
                    METHODS[model].replace("LW shrinkage", "LW"),
                    _number(
                        row.annual_alpha_arithmetic, percent=True, digits=2, signed=True
                    ),
                    _interval(
                        row.annual_alpha_ci95_low,
                        row.annual_alpha_ci95_high,
                        percent=True,
                        digits=2,
                    ),
                    _number(row.beta_market, signed=True),
                ]
            )
    y = tab(rows, [142, 92, 76, 138, 76], y, size=8.0, height=20)
    y = text(
        "Monthly portfolio returns compound the daily net ledger; subtract the same monthly RF once. Active spreads are Corrlib minus the matched benchmark, so RF cancels. Annual alpha and limits are twelve times the monthly intercept, an arithmetic convention rather than compounded investment profit.",
        y,
        size=8.7,
        leading=11.9,
    )
    y = text(
        "These realized-factor regressions help diagnose exposures. They are not an ex-ante strategy, causal attribution of model quality or out-of-sample alpha proof. All coefficients, portfolio-level regressions and intervals are retained in the machine-readable files, including unfavorable results. Alpha intervals are descriptive and do not correct the prior research search.",
        y,
        size=8.7,
        leading=11.9,
    )
    if "term" not in coefficients or not {
        "mktrf",
        "smb",
        "hml",
        "umd",
        "const",
    }.issubset(set(coefficients.term)):
        raise ValueError(
            "Factor coefficient output must preserve all four factors and the intercept."
        )
    finish(y, 8)

    # 9: keep every fixed period and omitted year; do not pick a winning window.
    y = page(
        9,
        "Performance stability across time",
        "Original continuous ledgers are preserved. Neither the rules nor holdings are retrained or reset at calendar boundaries.",
    )
    rows = [["Corrlib minus LW Sharpe", "Full sample", "2020-2022", "2023 onward"]]
    for family in FAMILIES:
        values = []
        for period in ("full_sample", "2020_2022", "2023_onward"):
            part = periods.loc[periods.period.eq(period)].set_index("strategy")
            values.append(
                _number(
                    part.loc[f"{family}__corrlib", "sharpe"]
                    - part.loc[f"{family}__shrinkage", "sharpe"],
                    signed=True,
                )
            )
        rows.append([RULES[family], *values])
    y = tab(rows, [194, 110, 110, 110], y)
    y = heading(c, "Leave one calendar year out: spread range and positive counts", y)
    rows = [["Rule", "Versus LW", "Versus PCA5", "Versus prior intraday"]]
    for family in FAMILIES:
        cells = []
        for model in MODELS[1:]:
            part = leaveouts.loc[
                leaveouts.family.eq(family) & leaveouts.benchmark.eq(model)
            ]
            if part.empty or part.excluded_year.duplicated().any():
                raise ValueError(
                    "Every leave-one-year-out comparison needs unique excluded years."
                )
            values = part.sharpe_difference
            cells.append(
                f"{values.min():+.3f} / {values.max():+.3f}\nPositive {int((values > 0).sum())}/{len(values)}"
            )
        rows.append([RULES[family], *cells])
    y = tab(rows, [194, 110, 110, 110], y, size=8.2, height=34)
    y = text(
        "The range is the minimum/maximum Corrlib-minus-benchmark Sharpe after excluding each available year; positive counts retain every exclusion. Omitting observations is a sensitivity calculation, not an investable stitched NAV path. January-June 2026 is a partial year and remains explicitly labelled in the full calendar-year tables.",
        y,
    )
    y = box(
        "Interpretation",
        "A result concentrated in one market episode is weaker evidence of a general improvement. Stable signs can be informative, but selecting the favorable half, year or exclusion after inspection is not an independent test.",
        y,
    )
    finish(y, 9)

    # 10: only the six original primary economic comparisons, with every block.
    y = page(
        10,
        "Dependence and interval sensitivity",
        "The six original new-strategy comparisons are repeated at every declared block length. No winning block is selected.",
    )
    rows = [
        [
            "Rule",
            "Vs",
            "Mos",
            "Sharpe diff.",
            "Nominal 95% interval",
            "Adjusted interval",
        ]
    ]
    for family in NEW_FAMILIES:
        for model in ("shrinkage", "pca5"):
            for block in (6, 12, 18):
                selected = blocks.loc[
                    blocks.family.eq(family)
                    & blocks.benchmark.eq(model)
                    & blocks.block_months.eq(block)
                ]
                if len(selected) != 1:
                    raise ValueError(
                        "Keep every declared block/family/benchmark sensitivity row."
                    )
                row = selected.iloc[0]
                rows.append(
                    [
                        RULES[family],
                        "LW" if model == "shrinkage" else "PCA5",
                        str(block),
                        _number(row.sharpe_difference, signed=True),
                        _interval(row.sharpe_ci_low, row.sharpe_ci_high),
                        _interval(
                            row.familywise_sharpe_ci_low, row.familywise_sharpe_ci_high
                        ),
                    ]
                )
    y = tab(rows, [123, 43, 42, 62, 127, 127], y, size=7.9, height=20)
    y = text(
        "Resample paired circular calendar-month blocks and recompute daily Sharpe. Adjusted intervals use the original six-comparison Bonferroni confidence level (99.1667%); they do not adjust every earlier strategy/model/metric search or make the added intraday benchmark confirmatory. A short sample contains few independent long blocks, and extreme bootstrap tails are noisy.",
        y,
        size=8.6,
        leading=11.6,
    )
    finish(y, 10)

    # 11: same basket creates a genuine matched aggregate-risk diagnostic.
    y = page(
        11,
        "Risk calibration of the same basket",
        "Stock momentum selection is identical across methods. Correlation changes only predicted basket risk and its stock/cash scaling.",
    )
    b = basket.set_index("model")
    rows = [
        [
            "Method",
            "Variance MSE",
            "QLIKE",
            "Actual ann. vol.",
            "Monthly target MAE",
            "Monthly target RMSE",
        ]
    ]
    for model in MODELS:
        volatility, mae, rmse = _portfolio_risk(
            daily, f"momentum_vol10__{model}", target
        )
        rows.append(
            [
                METHODS[model],
                f"{b.loc[model, 'variance_mse']:.5f}",
                _number(b.loc[model, "qlike"], digits=4),
                _number(volatility, percent=True, digits=2),
                _number(mae, percent=True, digits=2),
                _number(rmse, percent=True, digits=2),
            ]
        )
    y = tab(rows, [144, 79, 64, 79, 79, 79], y, size=8.1)
    y = text(
        "Lower variance MSE/QLIKE is better. Every model forecasts the exact same fixed momentum basket, and every forecast is compared with the same subsequently observed whole-month daily-close basket variance. This diagnostic avoids crediting a different stock selection as better aggregate-risk forecasting.",
        y,
    )
    y = text(
        f"The separate target-error columns use realized strategy monthly annualized volatility around the fixed {target:.0%} target. Forecast risk, cash clipping, delayed execution, within-month drift and shocks mean exact target attainment is not guaranteed. Whole-month covariance and the delayed-execution earned-return horizon are not identical.",
        y,
    )
    if "fixed_momentum" in scores.index:
        fixed = scores.loc["fixed_momentum"]
        core = scores.loc["momentum_vol10__corrlib"]
        y = box(
            "Keep the unscaled control visible",
            f"Fully invested common momentum has Sharpe {_number(fixed.sharpe)} and volatility {_number(fixed.annual_volatility, percent=True, digits=2)}. Corrlib's risk-controlled version has Sharpe {_number(core.sharpe)} and volatility {_number(core.annual_volatility, percent=True, digits=2)}. Higher exposure/CAGR alone does not establish better risk calibration; lower risk can also come with lower risk-adjusted return.",
            y,
        )
    monthly_risk = daily.loc[daily.strategy.str.startswith("momentum_vol10__")].copy()
    monthly_risk["month"] = (
        pd.to_datetime(monthly_risk.date).dt.to_period("M").astype(str)
    )
    vols = monthly_risk.groupby(
        ["month", "strategy"]
    ).net_return.std().unstack() * np.sqrt(252)
    y = heading(c, "Realized monthly annualized volatility", y)
    y = plot(
        vols.index,
        {
            **{METHODS[m]: vols[f"momentum_vol10__{m}"] for m in MODELS},
            f"{target:.0%} target": np.full(len(vols), target),
        },
        y,
        height=170,
    )
    finish(y, 11)

    # 12: make the unresolved gate actionable to the upstream team.
    y = page(
        12,
        "Handoff and remaining validation",
        "A reproducible downstream result and a point-in-time research design require different evidence. Preserve both workstreams.",
    )
    y = heading(c, "Upstream fixes and evidence to request", y)
    y = tab(
        [
            ["Required check", "Concrete evidence or change"],
            [
                "Separate inference rows from labels",
                "Build origin eligibility from origin-known membership/data rules. Keep future target missingness as an outcome flag, not an inference-universe filter.",
            ],
            [
                "Audit model-input aggregation",
                "Ensure market/HMM aggregates, stock lists and feature pools do not inherit a forward-label availability mask. A training-label mask must stay separate.",
            ],
            [
                "Pin actual producer provenance",
                "Record commit, export revision, training windows, feature as-of maxima, data cutoff and eligibility policy for the supplied matrices.",
            ],
            [
                "Resolve missing origin securities",
                "Explain SVB/Signature and other omitted member-months; distinguish genuine origin-known exclusions from later data/target availability.",
            ],
            [
                "Rerun after eligibility validation",
                "Generate complete origin-defined forecasts and rerun the same frozen downstream tests before an unconditional PIT S&P 500 claim.",
            ],
        ],
        [157, 367],
        y,
        size=8.6,
        height=34,
    )
    y = heading(c, "Files the group should retain", y)
    y = text(
        "<b>Inputs:</b> archived PERMNO pair forecasts/caps; native daily and monthly CRSP total returns and delisting records; the CRSP S&amp;P-universe index proxy; monthly decimal FF factors. Prior intraday labels are copied only after their month has completed.",
        y,
    )
    y = text(
        "<b>Outputs:</b> four-method accuracy and ERP forecasts/inference; all primary performance and cost grids; active-spread factor estimates; every stability and block sensitivity; matched risk diagnostics; source/holding coverage; the manifest and independent audit records. Keep the CSVs and settings with any report table.",
        y,
    )
    revision = escape(str(meta.get("git_revision", "See manifest")))
    y = text(
        f"<b>Provenance:</b> executed code revision {revision}. Input, evaluation-source and protocol hashes belong in the run manifest. Private source data, detailed derived results and this PDF remain outside version control; code, tests and specifications follow the authorized testing-branch workflow.",
        y,
        size=8.7,
        leading=11.8,
    )
    y = box(
        "What to claim now",
        "Report conditional forecast and strategy comparisons with their uncertainty, unfavorable outcomes and historical-search limitation. Do not certify the study as 100% point-in-time correct until the upstream eligibility/publication gate is closed. A candid, reproducible limitation is part of good research.",
        y,
    )
    finish(y, 12)

    # 13: retain producer-supplied benchmark context, without inventing matrices.
    producer_names = {
        "corrlib": "Corrlib",
        "HAR": "HAR",
        "blt_lasso": "BLT-Lasso",
        "leg2_no_regime": "Leg 2, no regime",
        "leg1_no_regime": "Leg 1, no regime",
        "hmm_leg1": "HMM leg 1",
        "hmm_leg2": "HMM leg 2",
        "persistence": "Producer persistence",
        "sector_block": "Sector block",
    }
    producer_full = producer_summary.loc[
        producer_summary.scope.eq("all_archive_months")
    ].set_index("model")
    producer_test = producer_summary.loc[
        producer_summary.scope.eq("common_test")
    ].set_index("model")
    if (
        producer_full.index.has_duplicates
        or producer_test.index.has_duplicates
        or set(producer_full.index) != set(producer_test.index)
        or not {"corrlib", "HAR", "blt_lasso"}.issubset(producer_full.index)
    ):
        raise ValueError("Retain every unique producer model in both declared scopes.")
    order = [m for m in producer_names if m in producer_full.index]
    order.extend(sorted(set(producer_full.index) - set(order)))
    reported = producer_r2.set_index("model")
    if reported.index.has_duplicates or not set(order).issubset(reported.index):
        raise ValueError("Every producer model needs a reported-R2 reconciliation row.")
    y = page(
        13,
        "Producer benchmark context",
        "Additional supplied aggregate files include HAR, BLT-Lasso and ablation results. They are relevant context, even without their pair forecast matrices.",
    )
    y = box(
        "Keep aggregate evidence separate from same-pair evidence",
        "The source supplies monthly aggregate losses and reported OOS R2, not all benchmark pair forecasts. These numbers must not be silently omitted, but they also must not be treated as independently verified common-support pair MSPE. No HAR/BLT portfolio or ERP forecast is reconstructed from aggregate scores.",
        y,
    )
    rows = [
        [
            "Producer model",
            "Common-test scaled loss*",
            "Full-archive scaled loss*",
            "Full conditional gain vs HAR*",
            "Producer full EW R2**",
        ]
    ]
    for model in order:
        full, common = producer_full.loc[model], producer_test.loc[model]
        rows.append(
            [
                producer_names.get(model, model),
                _number(common.mse_using_native_pair_count, digits=5),
                _number(full.mse_using_native_pair_count, digits=5),
                _number(full.relative_mse_vs_HAR, percent=True, digits=2, signed=True),
                _number(
                    reported.loc[model, "reported_full_r2_ew"],
                    percent=True,
                    digits=2,
                    signed=True,
                ),
            ]
        )
    y = tab(rows, [126, 97, 97, 99, 105], y, size=8.1, height=23)
    y = text(
        "<b>* Conditional scaling:</b> divide each month's source squared off-diagonal Frobenius loss by twice the native Corrlib observed-pair count, then average months equally. This is a model's pair MSPE when its evaluated pair count matches the native count; an independent same-pair comparison also needs matching pair IDs. Corrlib totals reconcile, but the other counts/masks remain unverified. File-month coverage is not a model-specific pair count.",
        y,
        size=8.7,
        leading=11.8,
    )
    y = text(
        "<b>** Producer reported R2:</b> the supplied full-period statistic is compared with its reconstruction, 1 - sum(model raw loss) / sum(HAR raw loss). That pooled raw-loss ratio is different from the equal-month conditionally scaled ratio in the preceding column. Both retain the source's unverified pair-support limitation.",
        y,
        size=8.7,
        leading=11.8,
    )
    y = text(
        "All available producer identifiers are retained, including results unfavorable to Corrlib. Producer persistence is not assumed identical to the new prior-intraday-plus-LW-gap-fill diagnostic. Model names alone do not reveal the producer's training, eligibility or missing-forecast policy.",
        y,
        size=8.7,
        leading=11.8,
    )
    finish(y, 13)

    # 14: reconciliation closes an arithmetic check, not an unknown support mask.
    y = page(
        14,
        "What producer totals can verify",
        "Reconcile units and dates, preserve all source benchmarks, and state exactly which remaining comparisons need pair-level outputs.",
    )
    error = float(producer_reconciliation.absolute_mse_error.max())
    reconciled_months = len(producer_reconciliation)
    y = text(
        f"<b>Core-only arithmetic check:</b> producer origin dates map to native target = origin + one month. Across {reconciled_months} aligned months, source Corrlib loss / (2 x native pair count) matches native Corrlib MSE, with maximum absolute discrepancy {error:.2e}. Matching the Corrlib total validates that alignment/normalization for Corrlib; it cannot identify another model's evaluated pairs.",
        y,
    )
    rows = [
        [
            "Corrlib versus",
            "Mean scaled-loss difference",
            "95% month-block interval",
            "Same-pair support verified?",
        ]
    ]
    for row in producer_intervals.itertuples(index=False):
        rows.append(
            [
                producer_names.get(row.benchmark, row.benchmark),
                f"{row.mean_normalized_loss_difference:+.5f}",
                _interval(row.ci_95_low, row.ci_95_high, digits=5),
                "No" if not row.pair_support_verified else "Yes",
            ]
        )
    y = tab(rows, [132, 132, 165, 95], y, size=8.3, height=25)
    y = text(
        "Negative differences favor Corrlib only for the displayed conditionally scaled aggregate quantity. These intervals do not become certified common-pair forecast-MSPE inference merely because they resample months. The producer's reported DM tests are not independently reproduced from aggregate columns and are not presented here as pair-level proof.",
        y,
        size=8.8,
        leading=12,
    )
    y = tab(
        [
            ["Evidence", "What is established", "What remains open"],
            [
                "Native Corrlib reconciliation",
                "Dates, factor-of-two convention and Core arithmetic align",
                "Other models' pair IDs and counts",
            ],
            [
                "Reported pooled R2",
                "Source totals reproduce their stated pooled formula",
                "Common support, producer revision and causal eligibility",
            ],
            [
                "Reviewed metric path",
                "Model-specific finite masks and external joins can alter support",
                "Actual missing-pair masks used in this archive",
            ],
            [
                "HAR/BLT aggregate scores",
                "Additional reported baseline context is available",
                "Their complete matrices, ERP predictors and portfolio backtests",
            ],
        ],
        [133, 198, 193],
        y,
        size=8.5,
        height=32,
    )
    y = box(
        "Producer handoff for an independently comparable benchmark",
        "Request origin-eligible pair forecasts for every model, nullable realized labels, per-model finite-pair masks/counts and common-support loss summaries, plus the producer revision and origin-universe provenance. Retain model-specific coverage separately. Aggregate losses cannot reconstruct correlation matrices, so filling those missing forecasts with a guessed model would change the experiment.",
        y,
    )
    finish(y, 14)
    c.save()
