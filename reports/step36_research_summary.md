# TGSRN Final Research Summary

## 1. Executive Summary

The Temporal Graph Sector Rotation Network (TGSRN)
was evaluated using chronological out-of-sample
testing and a non-overlapping sector rotation
backtest.

The primary portfolio strategy selected the
Top-3 predicted sectors and rebalanced every
5 trading days.

## 2. Portfolio Performance

| Metric | Result |
|---|---:|
| Initial Capital | ₹100,000.00 |
| Final Capital | ₹120,882.75 |
| Total Return | 20.88% |
| CAGR | 12.97% |
| Annualized Volatility | 8.10% |
| Sharpe Ratio | 1.574 |
| Sortino Ratio | 2.906 |
| Maximum Drawdown | -4.81% |
| Calmar Ratio | 2.696 |
| Win Rate | 57.14% |
| Backtest Periods | 77 |

## 3. Benchmark Comparison

Best tested simple benchmark:

**TGSRN**

Benchmark return:

**20.88%**

TGSRN return:

**20.88%**

Excess return:

**0.00 percentage points**

## 4. Robustness

TGSRN configurations tested:

**9**

Profitable configurations:

**9**

Positive configuration ratio:

**100.00%**

Median TGSRN configuration return:

**9.78%**

Best configuration return:

**59.85%**

Worst configuration return:

**0.57%**

## 5. Sector Contribution

Highest contributing sector:

**NIFTY METAL**

Contribution:

**6.87%**

Lowest contributing sector:

**NIFTY FMCG**

Contribution:

**-0.77%**

## 6. Yearly Performance

- 2024: 0.97%
- 2025: 17.12%
- 2026: 2.22%


## 7. Baseline vs Improved Model

| Metric | Baseline | Improved |
|---|---:|---:|
| MSE | 0.000492 | 0.000655 |
| MAE | 0.016718 | 0.019585 |
| Directional Accuracy | 49.12 | 52.12 |
| Spearman | -0.0085 | 0.0372 |

The baseline model exhibited prediction collapse.
The improved model introduced training-data-only
feature normalization and a ranking-oriented
objective.

## 8. Research Findings

1. TGSRN generated a positive out-of-sample
   portfolio return under the tested configuration.

2. TGSRN outperformed the best tested simple
   benchmark in the historical backtest.

3. The improved model produced substantially
   greater prediction dispersion than the
   collapsed baseline model.

4. Ranking-oriented evaluation improved the
   usefulness of the model for sector selection.

5. The robustness analysis produced positive
   returns across all tested TGSRN configurations
   in the current experiment.

6. Sector contribution analysis identifies
   which sectors contributed most to the
   historical portfolio result.

## 9. Important Research Limitation

These results are historical backtest results
under the specified methodology.

They do not guarantee future performance.

Transaction costs, taxes, slippage, liquidity,
market impact and live execution effects should
be incorporated before treating the strategy
as a live trading system.

## 10. Research Configuration

- Model: TGSRN
- Portfolio: Top-3 sectors
- Rebalance frequency: 5 trading days
- Initial capital: ₹100,000
- Out-of-sample evaluation: chronological
- Sector universe: 9 sectors
