"""Retrospective monthly factor attribution, never a return-forecasting strategy.

Daily portfolio/RF returns and monthly factors are decimal simple returns. Dates
are timezone-naive exchange session dates. Annual alpha and its interval are
12 times the monthly regression intercept, an arithmetic reporting convention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

FACTOR_COLUMNS = ["mktrf", "smb", "hml", "umd"]
FIT_KIND = "Retrospective factor attribution; not a tradable forecast"


def _dates(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if parsed.isna().any() or parsed.dt.tz is not None:
        raise ValueError(f"{name} must be observed timezone-naive dates.")
    if not parsed.eq(parsed.dt.normalize()).all():
        raise ValueError(f"{name} must be session dates, without intraday times.")
    return parsed


def _finite_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{name} must contain only finite observations; no rows are dropped.")


def _monthly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    columns = ["date", "strategy", "net_return", "risk_free_return"]
    if not set(columns) <= set(daily) or daily.empty:
        raise ValueError("Need nonempty daily date/strategy/net_return/risk_free_return data.")
    frame = daily[columns].copy(deep=True)
    if frame.strategy.isna().any() or frame.strategy.astype(str).str.strip().eq("").any():
        raise ValueError("Every portfolio needs an observed nonempty strategy identifier.")
    frame["strategy"] = frame.strategy.astype(str)
    frame["date"] = _dates(frame.date, "Portfolio dates")
    if frame.duplicated(["strategy", "date"]).any():
        raise ValueError("Duplicate strategy/date in daily portfolio ledger.")
    _finite_columns(frame, ["net_return", "risk_free_return"], "Daily returns and RF")
    if (frame.net_return < -1).any() or (frame.risk_free_return <= -1).any():
        raise ValueError("Daily simple net returns must be >= -1 and RF must exceed -1.")
    reference = None
    for _, part in frame.groupby("strategy", sort=True):
        observed = part.sort_values("date").set_index("date")
        if reference is None:
            reference = observed
        elif not reference.index.equals(observed.index):
            raise ValueError("All portfolios must have the same complete daily calendar.")
        elif not np.allclose(
            reference.risk_free_return, observed.risk_free_return, rtol=0, atol=1e-14
        ):
            raise ValueError("All portfolios must use the same date-specific RF series.")
    frame["month"] = frame.date.dt.to_period("M")
    monthly = frame.groupby(["strategy", "month"], sort=True)[
        ["net_return", "risk_free_return"]
    ].agg(lambda observations: (1 + observations).prod() - 1)
    return monthly.reset_index()


def factor_attribution(
    daily: pd.DataFrame, factors: pd.DataFrame, hac_lags: int = 6
) -> pd.DataFrame:
    """Regress monthly portfolio excess returns and matched active differences.

    Factors require date,mktrf,smb,hml,umd,rf in DECIMALS. Monthly excess returns
    subtract compounded RF from the DAILY LEDGER once; factors.rf is validated,
    not subtracted again. Each corrlib family must include persistence and
    daily_historical on identical calendars. Extra earlier factor history is
    allowed, but missing/duplicate analysis months are never silently dropped.

    Output contains kind=portfolio or active and strategy/comparison identifiers,
    monthly alpha, arithmetic annual alpha/95% limits, HAC alpha t-statistic,
    factor betas, adjusted R2 and observation count. HAC is Bartlett/Newey-West
    with the stated monthly lags, no small-sample correction and normal intervals.
    """
    if not isinstance(hac_lags, (int, np.integer)) or isinstance(hac_lags, bool) or hac_lags < 0:
        raise ValueError("HAC lag count must be a nonnegative integer.")
    monthly = _monthly_returns(daily)
    months = pd.PeriodIndex(sorted(monthly.month.unique()), freq="M")
    if len(months) < 24:
        raise ValueError("Factor attribution requires at least 24 monthly observations.")
    if list(months) != list(pd.period_range(months.min(), months.max(), freq="M")):
        raise ValueError("Portfolio months must be consecutive; no gaps are dropped.")
    if hac_lags >= len(months):
        raise ValueError("HAC lag count must be smaller than the number of observed months.")
    required = ["date", *FACTOR_COLUMNS, "rf"]
    if not set(required) <= set(factors) or factors.empty:
        raise ValueError("Need monthly date,mktrf,smb,hml,umd,rf factors in decimal units.")
    factor = factors[required].copy(deep=True)
    factor["date"] = _dates(factor.date, "Factor dates")
    factor["month"] = factor.date.dt.to_period("M")
    if factor.month.duplicated().any():
        raise ValueError("Duplicate factor month; provide one observed factor row per month.")
    _finite_columns(factor, [*FACTOR_COLUMNS, "rf"], "Monthly factors")
    if (factor.rf <= -1).any():
        raise ValueError("Monthly factor RF must exceed -1 in decimal simple-return units.")
    factor = factor.set_index("month")
    if not set(months) <= set(factor.index):
        raise ValueError("Missing factors for an analysis month; no observations are dropped.")
    design = sm.add_constant(factor.loc[months, FACTOR_COLUMNS], has_constant="add")
    if np.linalg.matrix_rank(design.to_numpy()) != len(FACTOR_COLUMNS) + 1:
        raise ValueError("Factor attribution requires a full-rank four-factor design.")
    net = monthly.pivot(index="month", columns="strategy", values="net_return").reindex(months)
    funding = monthly.pivot(index="month", columns="strategy", values="risk_free_return")
    funding = funding.reindex(index=months, columns=net.columns)
    if net.isna().any().any() or funding.isna().any().any():
        raise ValueError("Every strategy needs every analysis month; no rows are dropped.")

    def regression(response: pd.Series, *, kind: str, strategy="", candidate="", benchmark=""):
        values = response.to_numpy(dtype=float)
        if np.ptp(values) <= 1e-14:
            # For a constant excess return, residual variance and inference are
            # degenerate. Do not manufacture a finite t-statistic or adjusted R2.
            intercept = float(values.mean())
            betas = np.zeros(4)
            lower, upper, t_alpha, adjusted_r2 = intercept, intercept, np.nan, np.nan
        else:
            fit = sm.OLS(response, design, missing="raise").fit(
                cov_type="HAC",
                cov_kwds={"maxlags": int(hac_lags), "use_correction": False},
                use_t=False,
            )
            intercept = float(fit.params["const"])
            betas = fit.params[FACTOR_COLUMNS].to_numpy()
            lower, upper = fit.conf_int(alpha=0.05).loc["const"].to_numpy()
            t_alpha = float(fit.tvalues["const"])
            adjusted_r2 = float(fit.rsquared_adj)
        comparison = f"{candidate} - {benchmark}" if kind == "active" else ""
        return {
            "strategy": strategy,
            "comparison": comparison,
            "kind": kind,
            "candidate": candidate,
            "benchmark": benchmark,
            "n_months": len(months),
            "monthly_alpha": intercept,
            "annual_alpha_arithmetic": intercept * 12,
            "hac_t_alpha": t_alpha,
            "ci95_low": float(lower) * 12,
            "ci95_high": float(upper) * 12,
            "beta_market": float(betas[0]),
            "beta_smb": float(betas[1]),
            "beta_hml": float(betas[2]),
            "beta_momentum": float(betas[3]),
            "adjusted_r2": adjusted_r2,
            "hac_lags": int(hac_lags),
            "fit_kind": FIT_KIND,
        }

    rows = [
        regression(net[name] - funding[name], kind="portfolio", strategy=name)
        for name in net.columns
    ]
    suffix = "__corrlib"
    for candidate in net.columns[net.columns.str.endswith(suffix)]:
        family = candidate[: -len(suffix)]
        for model in ["persistence", "daily_historical"]:
            benchmark = f"{family}__{model}"
            if benchmark not in net:
                raise ValueError(f"Missing matched active-comparison portfolio {benchmark}.")
            rows.append(
                regression(
                    net[candidate] - net[benchmark],
                    kind="active",
                    candidate=candidate,
                    benchmark=benchmark,
                )
            )
    return pd.DataFrame(rows)
