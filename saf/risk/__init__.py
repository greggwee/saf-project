"""saf.risk: simulated alpha with a target IC and a risk-managed market-neutral book.

Spec: docs/risk/SPEC.md; decisions: docs/risk/DECISIONS.md. Modules:

    alpha       IC_t OU process, AR(1) signal error, scores and alpha_hat (writeup §2-3)
    factors     factor loadings, residual returns, true alpha (eq. 1, 4)
    vol         lag-adjusted EWMA and GARCH(1,1) monthly vols (eq. 19-21)
    covariance  Sigma = D C D, correlation checks and providers (eq. 18)
    optimizer   the constrained Markowitz book with a vol target (eq. 13-17)
    backtest    the daily loop
    validation  bias ratio, covariance horse race, fundamental law (writeup §6)
    synthetic   synthetic factor market with known covariance
"""
from .alpha import ErrorProcess, ICProcess
from .backtest import BacktestConfig, BacktestResult, run_backtest
from .optimizer import OptimizeResult, RiskConfig, optimize_book

__all__ = ["ErrorProcess", "ICProcess", "BacktestConfig", "BacktestResult", "run_backtest",
           "OptimizeResult", "RiskConfig", "optimize_book"]
