# Additional strategy results

Generated from the declared 2023-2025,20-stock,63-session,5bps case. See the frozen protocol and guide for assumptions.

| Strategy | Corrlib Sharpe | Persistence Sharpe | Daily historical Sharpe |
| --- | --- | --- | --- |
| max_diversification | 0.393 | 0.362 | 0.210 |
| momentum_tracking | 0.714 | 0.594 | 0.684 |
| vol_target_ew | 0.815 | 0.825 | 0.738 |
| gmv | 0.220 | 0.332 | 0.233 |

Equal weight Sharpe: 0.862. SPY hold Sharpe: 1.127.

Maximum diversification and common-signal momentum improve model-relative results in this sample. Ordinary GMV remains unfavorable; risk targeting does not beat persistence. Simple equal weight and SPY remain stronger references. Main Sharpe-difference intervals include zero, and all comparisons are conditional on the disclosed development search. These results do not establish general model or investment superiority.

Maximum diversification stays ahead of both covariance baselines on the 20-stock 252-day sensitivity and 0/10 bps primary-window cost cases. The 8-stock comparisons are mixed, especially against daily historical covariance. Do not choose the sample or window after viewing these tables.

All earlier screening results are preserved in the local study/development_screening folder. No raw data or generated artifacts are committed.

## Separately frozen native historical extension

Native CRSP stock total returns reproduced the original 2023-2025 Sharpe comparison to rounding. The unchanged rules were also evaluated on January-June 2026 after the extension protocol was recorded and before calculating its strategy outcomes. The market history already existed; this is a retrospective historical extension, not prospective trading performance.

| Maximum-diversification method | Six-month net return | Annualized volatility | Descriptive Sharpe |
| --- | --- | --- | --- |
| corrlib | 10.49% | 10.27% | 1.692 |
| persistence | 5.53% | 10.87% | 0.737 |
| daily_historical | 7.44% | 12.43% | 0.955 |

Equal weight returned 19.97%, with Sharpe 2.613. The native CRSP index reference returned 9.64%; it is a hypothetical index tracker, not observed SPY ETF execution.

Maximum diversification stays ahead of both covariance baselines across all declared 2026 stock/window/cost cases. Momentum and GMV remain mixed or unfavorable; all outcomes are retained. Six months is too short for a robust Sharpe claim. No short-period confidence interval was generated.

## Attribution and data quality

A retrospective four-factor attribution (market, size, value and momentum; 36 monthly observations; HAC 6) finds no established positive active alpha relative to either covariance baseline. It is an explanatory diagnostic added after the comparison, not a trading signal or a new strategy-selection step.

The full native input audit covers 138 origins: 118 complete forecast matrices, 77 complete 63-session return windows, 67 satisfying both, 13 matching the intended eligible PIT set exactly, and 8 satisfying all checks. There are 67 missing pair cells and 468 missing eligible member-months under those stated conventions. These are inputs to investigate, not evidence by themselves of leakage. No full 500-stock portfolio was fabricated by filling data or dropping future failures.
