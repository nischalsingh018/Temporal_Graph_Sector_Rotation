# TGSRN — Temporal Graph Sector Rotation Network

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

> **Important:** The reported performance figures are historical backtest
> results and do not guarantee future investment performance.

---

## Research Objective

The objective is to determine whether a temporal graph representation of
Indian equity sectors can improve cross-sectional sector selection over
simple technical-ranking approaches.

The model forecasts sector returns over a:

**5-trading-day prediction horizon**

The forecasts are then ranked across the nine sectors.

The final strategy selects:

**Top 3 predicted sectors**

with equal portfolio weights and a:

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
| Features / sector | 19 |
| Prediction horizon | 5 trading days |

## Chronological split

### Training

2016-01-21 → 2023-05-22

**1,793 samples**

### Validation

2023-05-23 → 2024-12-13

**384 samples**

### Test

2024-12-16 → 2026-07-13

**385 samples**

The temporal leakage check passed.

---

# Feature Engineering

The model uses 19 sector-level market features.

Major feature groups include:

### Momentum

- 5-day momentum
- 20-day momentum
- 60-day momentum
- 120-day momentum

### Relative Strength

- 5-day relative strength
- 20-day relative strength
- 60-day relative strength
- broader relative-strength measure

### Trend

- price vs MA20
- price vs MA50
- price vs MA200
- MA20 vs MA50
- MA50 vs MA200
- 20-day trend slope

### Risk

- 5-day volatility
- 20-day volatility
- 60-day volatility
- downside volatility

---

# Dynamic Graph Representation

Each sector is represented as a graph node.

Edges represent relationships between sector return series.

Therefore, the market is represented as a sequence of graphs rather than
as independent sector time series.

The final graph tensor has:

```text
Samples:     2,562
Nodes:       9
Graph size:  9 × 9

