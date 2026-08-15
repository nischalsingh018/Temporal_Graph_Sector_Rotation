# TGSRN - Temporal Graph Sector Rotation Network
## Live Demo

🚀 **Interactive Dashboard:**
https://temporalgraphsectorrotation-nsg.streamlit.app/

📦 **GitHub Repository:**
https://github.com/nischalsingh018/Temporal_Graph_Sector_Rotation

📄 **Research Report:**
`reports/TGSRN_Final_Research_Report.pdf`

---
---

## System Architecture

TGSRN follows an end-to-end quantitative research pipeline:

```mermaid
flowchart TD

    A[Indian Equity Sector Market Data]
    B[Data Validation & Cleaning]
    C[Feature Engineering<br/>19 Features / Sector]
    D[Dynamic Sector Graph<br/>9 Nodes x 9 Nodes]
    E[Temporal Graph Model]
    F[5-Day Sector Return Forecast]
    G[Cross-Sectional Ranking]
    H[Top-3 Sector Selection]
    I[Equal-Weight Portfolio]
    J[5-Day Rebalance]
    K[Out-of-Sample Backtest]
    L[Benchmark Comparison]
    M[Robustness & Risk Analysis]
    N[Streamlit Research Dashboard]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    K --> M
    L --> N
    M --> N

```
## Project Highlights

TGSRN is an end-to-end quantitative research project that combines
temporal modeling, dynamic sector relationships, graph-based neural
modeling, cross-sectional ranking, systematic portfolio construction,
out-of-sample backtesting, benchmark comparison, and robustness analysis.

### Key Backtest Results

| Metric | TGSRN |
|---|---:|
| Test Period | 2024-12-16 to 2026-07-13 |
| Initial Capital | INR 100,000 |
| Final Capital | INR 120,882.75 |
| Total Return | **20.88%** |
| CAGR | **12.97%** |
| Annualized Volatility | 8.10% |
| Sharpe Ratio | **1.574** |
| Sortino Ratio | **2.906** |
| Maximum Drawdown | **-4.81%** |
| Calmar Ratio | 2.696 |
| Win Rate | **57.14%** |

### Benchmark Result

TGSRN achieved a **20.88%** total return during the out-of-sample
test period.

The best simple benchmark tested, Trend / Price vs MA200, returned
**4.11%**.

**TGSRN excess return: +16.77 percentage points.**

> Historical backtest results do not guarantee future investment performance.
## Quantitative Research Project

TGSRN is a graph-based quantitative research framework for forecasting
Indian equity sector returns and evaluating a systematic sector-rotation
strategy.

The project combines:

- sector-level financial features
- temporal modeling
- dynamic sector relationships
- graph-based neural modeling
- cross-sectional sector ranking
- systematic portfolio construction
- out-of-sample evaluation
- benchmark comparison
- robustness analysis
- risk analytics

---

## Key Results

| Metric | Result |
|---|---:|
| Test period | 2024-12-16 to 2026-07-13 |
| Initial capital | INR 100,000 |
| Final capital | INR 120,882.75 |
| Total return | **20.88%** |
| CAGR | **12.97%** |
| Annualized volatility | 8.10% |
| Sharpe ratio | **1.574** |
| Sortino ratio | **2.906** |
| Maximum drawdown | **-4.81%** |
| Calmar ratio | 2.696 |
| Win rate | **57.14%** |
| Backtest periods | 77 |

### Benchmark comparison

| Strategy | Total Return |
|---|---:|
| **TGSRN** | **20.88%** |
| Trend / Price vs MA200 | 4.11% |
| Momentum 20D | -2.52% |
| Relative Strength 20D | -7.13% |

TGSRN exceeded the best simple benchmark tested by:

**16.77 percentage points**

> Historical backtest results do not guarantee future investment performance.

---

# Research Objective

The objective is to determine whether a temporal graph representation
of Indian equity sectors can improve cross-sectional sector selection
over simple technical-ranking approaches.

The model forecasts sector returns over a:

**5-trading-day prediction horizon**

Forecasts are ranked across the nine sectors.

The final systematic strategy selects:

**Top 3 predicted sectors**

using equal portfolio weights and a:

**5-trading-day rebalance frequency.**

---

# Sector Universe

The model contains nine sector indices:

1. NIFTY AUTO
2. NIFTY BANK
3. NIFTY FMCG
4. NIFTY IT
5. NIFTY MEDIA
6. NIFTY METAL
7. NIFTY PHARMA
8. NIFTY PSU BANK
9. NIFTY REALTY

---

# Dataset

The model-ready dataset contains:

| Property | Value |
|---|---:|
| Source observations | 23,643 |
| Temporal samples | 2,562 |
| Sector nodes | 9 |
| Features per sector | 19 |
| Prediction horizon | 5 trading days |

## Chronological split

### Training

2016-01-21 to 2023-05-22

**1,793 samples**

### Validation

2023-05-23 to 2024-12-13

**384 samples**

### Test

2024-12-16 to 2026-07-13

**385 samples**

The temporal leakage check passed.

---

# Feature Engineering

The model uses 19 sector-level market features.

## Momentum

- 5-day momentum
- 20-day momentum
- 60-day momentum
- 120-day momentum

## Relative Strength

- 5-day relative strength
- 20-day relative strength
- 60-day relative strength
- broader relative-strength measure

## Trend

- price vs MA20
- price vs MA50
- price vs MA200
- MA20 vs MA50
- MA50 vs MA200
- 20-day trend slope

## Risk

- 5-day volatility
- 20-day volatility
- 60-day volatility
- downside volatility

---
# Dynamic Graph Representation

Each sector is represented as a graph node.

Edges represent relationships between sector return series.

The market is therefore represented as a sequence of dynamic graphs
rather than as independent sector time series.

Final graph tensor:

```text
Samples:       2,562
Nodes:         9
Graph size:    9 x 9
Features:      19
---

# Research Visualizations

The repository includes the main research figures generated from the
out-of-sample backtest and robustness analysis.

### Equity Curve

![TGSRN Equity Curve](reports/figures/01_tgsrn_equity_curve.png)

### Drawdown

![TGSRN Drawdown](reports/figures/02_tgsrn_drawdown.png)

### TGSRN vs Benchmarks

![TGSRN vs Benchmarks](reports/figures/03_tgsrn_vs_benchmarks.png)

### Annual Performance

![TGSRN Annual Performance](reports/figures/04_tgsrn_annual_performance.png)

### Sector Contribution

![Sector Contribution](reports/figures/05_sector_contribution.png)

### Top-K Robustness

![Top-K Robustness](reports/figures/07_topk_robustness.png)
