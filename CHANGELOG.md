# Changelog

## 1.1.0

- European CSV exports: semicolon-separated files with decimal commas (`0,01`, `1.234,56`) and `31.12.2024` dates.
- Fix: files sorted newest first (common in broker and data-vendor exports) gave drawdowns whose trough came before the peak, and wrong returns with `--prices`. Such files are now reversed automatically with a warning; out-of-order or repeated dates are an error.
- Packaging: SPDX licence metadata (`license = "MIT"`), which setuptools will require from February 2027.

## 1.0.0

First release.

- `summary`: CAGR, volatility, Sharpe with analytic and stationary-bootstrap intervals, Sortino, Calmar, max drawdown, VaR/CVaR, skewness and kurtosis, hit rate, profit factor.
- `drawdowns`: the worst drawdown episodes with peak, trough and recovery dates.
- `compare`: ranks several return series and corrects their Sharpe ratios for the number of variants tried (Holm-adjusted p-values, Probabilistic and Deflated Sharpe Ratio).
- `deflate`: Deflated Sharpe Ratio, Bonferroni haircut and minimum track record length from numbers you already have.
- CSV input with returns or prices, percent signs, missing values, date columns and frequency presets.
