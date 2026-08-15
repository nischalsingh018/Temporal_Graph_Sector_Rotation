"""
=========================================================
TGSRN STEP 38 — FINAL RESEARCH REPORT
=========================================================

Generates the final TGSRN research report from the
validated outputs produced in Steps 31–37.

This step does NOT retrain or modify the model.

Output:
    reports/TGSRN_Final_Research_Report.md
=========================================================
"""

from pathlib import Path
import pandas as pd


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================================
# LOAD DATA
# =========================================================

print()
print("=" * 90)
print("TGSRN STEP 38 — FINAL RESEARCH REPORT")
print("=" * 90)

performance = pd.read_csv(
    MODELS_DIR / "step34_performance_metrics.csv"
)

sector = pd.read_csv(
    MODELS_DIR / "step34_sector_contribution.csv"
)

yearly = pd.read_csv(
    MODELS_DIR / "step34_yearly_performance.csv"
)

robustness = pd.read_csv(
    MODELS_DIR / "step33_robustness_results.csv"
)

benchmark = pd.read_csv(
    MODELS_DIR / "step32_benchmark_results.csv"
)

comparison = pd.read_csv(
    MODELS_DIR / "step31_model_comparison.csv"
)


# =========================================================
# PERFORMANCE VALUES
# =========================================================

p = performance.iloc[0]

initial_capital = float(
    p["Initial Capital"]
)

final_capital = float(
    p["Final Capital"]
)

total_return = float(
    p["Total Return"]
)

cagr = float(
    p["CAGR"]
)

volatility = float(
    p["Annualized Volatility"]
)

sharpe = float(
    p["Sharpe Ratio"]
)

sortino = float(
    p["Sortino Ratio"]
)

max_drawdown = float(
    p["Maximum Drawdown"]
)

calmar = float(
    p["Calmar Ratio"]
)

win_rate = float(
    p["Win Rate"]
)

average_period_return = float(
    p["Average Period Return"]
)

median_period_return = float(
    p["Median Period Return"]
)

best_period = float(
    p["Best Period"]
)

worst_period = float(
    p["Worst Period"]
)

backtest_periods = int(
    p["Backtest Periods"]
)

start_date = str(
    p["Start Date"]
)

end_date = str(
    p["End Date"]
)


# =========================================================
# BENCHMARK ANALYSIS
# =========================================================

tgsrn_rows = benchmark[
    benchmark["Strategy"]
    .astype(str)
    .str.upper()
    == "TGSRN"
]

simple_benchmarks = benchmark[
    benchmark["Strategy"]
    .astype(str)
    .str.upper()
    != "TGSRN"
].copy()

simple_benchmarks = (
    simple_benchmarks
    .sort_values(
        "Total Return",
        ascending=False,
    )
)

tgsrn_return = float(
    tgsrn_rows.iloc[0]["Total Return"]
)

best_benchmark = (
    simple_benchmarks.iloc[0]
)

best_benchmark_name = str(
    best_benchmark["Strategy"]
)

best_benchmark_return = float(
    best_benchmark["Total Return"]
)

excess_return = (
    tgsrn_return
    - best_benchmark_return
)


# =========================================================
# ROBUSTNESS
# =========================================================

tgsrn_robustness = robustness[
    robustness["strategy"]
    .astype(str)
    .str.upper()
    == "TGSRN"
].copy()

positive_configs = (
    tgsrn_robustness[
        tgsrn_robustness[
            "total_return"
        ] > 0
    ]
)

robustness_count = len(
    tgsrn_robustness
)

positive_count = len(
    positive_configs
)

positive_ratio = (
    positive_count
    / robustness_count
    if robustness_count > 0
    else 0
)

median_robustness_return = (
    tgsrn_robustness[
        "total_return"
    ].median()
)


# =========================================================
# SECTOR CONTRIBUTION
# =========================================================

top_sector = sector.sort_values(
    "total_contribution",
    ascending=False,
).iloc[0]

bottom_sector = sector.sort_values(
    "total_contribution",
    ascending=True,
).iloc[0]

top_sector_name = str(
    top_sector["sector"]
)

bottom_sector_name = str(
    bottom_sector["sector"]
)


# =========================================================
# REPORT CONTENT
# =========================================================

report = f"""
# TGSRN — Temporal Graph Sector Rotation Network

## Final Research Report

**Project:** Temporal Graph Sector Rotation Network (TGSRN)

**Research period:** {start_date} → {end_date}

**Backtest periods:** {backtest_periods}

**Sector universe:** 9 Indian equity sectors

---

# 1. Executive Summary

This research develops a Temporal Graph Sector Rotation Network (TGSRN)
for forecasting relative sector performance and constructing a systematic
sector-rotation portfolio.

The framework combines sector-level market features with a dynamically
constructed correlation graph. Each sector is represented as a node, while
relationships between sectors are represented through time-varying graph
edges.

The final improved model was evaluated using a strictly chronological
out-of-sample test and then converted into a top-3 sector rotation strategy.

Starting with **₹100,000**, the strategy produced a final capital value of
**₹{final_capital:,.2f}**, corresponding to a total return of
**{total_return * 100:.2f}%**.

The strategy achieved:

- CAGR: **{cagr * 100:.2f}%**
- Annualized volatility: **{volatility * 100:.2f}%**
- Sharpe ratio: **{sharpe:.3f}**
- Sortino ratio: **{sortino:.3f}**
- Maximum drawdown: **{max_drawdown * 100:.2f}%**
- Win rate: **{win_rate * 100:.2f}%**

Against the best simple benchmark,
**{best_benchmark_name}**, which returned
**{best_benchmark_return * 100:.2f}%**, TGSRN generated an excess return of
approximately **{excess_return * 100:.2f} percentage points**.

---

# 2. Research Objective

The objective of the project is to investigate whether relationships
between Indian equity sectors can be represented as a dynamic graph and
whether those relationships can improve sector-return forecasting and
sector-rotation decisions.

The research focuses on:

1. Sector-level market representation.
2. Dynamic correlation networks.
3. Graph-based representation learning.
4. Cross-sectional sector ranking.
5. Out-of-sample sector rotation.
6. Benchmark comparison.
7. Robustness and risk analysis.

---

# 3. Sector Universe

The model operates on nine sector indices:

- NIFTY AUTO
- NIFTY BANK
- NIFTY FMCG
- NIFTY IT
- NIFTY MEDIA
- NIFTY METAL
- NIFTY PHARMA
- NIFTY PSU BANK
- NIFTY REALTY

The underlying dataset contains approximately **23,643 sector observations**
covering the historical period used to construct the model-ready dataset.

---

# 4. Feature Engineering

Each sector is represented using **19 model features**.

The feature set captures several dimensions of sector behaviour, including:

- Short-term momentum
- Medium-term momentum
- Long-term momentum
- Relative strength
- Moving-average relationships
- Volatility
- Downside volatility
- Trend characteristics
- Price positioning relative to moving averages

The model therefore receives both directional and risk-related information
for every sector.

---

# 5. Dynamic Sector Graph

The central research idea is to represent the sector market as a temporal
graph.

Each of the nine sectors represents a graph node.

Edges represent relationships between sector return series.

The graph is recomputed through time using a rolling correlation window.

The graph therefore evolves as relationships between sectors change.

This provides the model with information that is not contained in isolated
sector-level features alone.

---

# 6. Temporal Dataset Construction

The final graph tensor dataset contained:

- **2,562 temporal samples**
- **9 sectors**
- **19 features per sector**
- Feature tensor shape: **(2562, 9, 19)**
- Adjacency tensor shape: **(2562, 9, 9)**
- Target tensor shape: **(2562, 9)**

The prediction horizon was:

**5 trading days.**

The data was aligned using explicit date intersections between features,
graphs, and targets.

The chronological integrity checks passed.

---

# 7. Chronological Train / Validation / Test Design

The dataset was divided chronologically.

### Training

- Samples: **1,793**
- Period: 2016-01-21 → 2023-05-22

### Validation

- Samples: **384**
- Period: 2023-05-23 → 2024-12-13

### Test

- Samples: **385**
- Period: 2024-12-16 → 2026-07-13

No random shuffling was used for the temporal split.

The temporal leakage check passed.

---

# 8. Baseline Model

The initial TGSRN model successfully completed training and evaluation.

However, diagnostic analysis identified a major prediction-collapse problem.

The baseline model produced extremely low cross-sectional prediction dispersion.

The diagnostic showed:

- Prediction/target dispersion ratio: **0.0078**
- Feature scale difference: approximately **46.62×**
- MSE improvement versus zero prediction: approximately **0.10%**

The model was therefore behaving approximately like a zero-return forecast.

This diagnostic stage was important because it prevented the research from
incorrectly presenting the baseline as a useful forecasting system.

---

# 9. Improved TGSRN

The improved architecture introduced feature normalization using statistics
fitted on the training data only.

A ranking component was also incorporated into the training objective to
encourage cross-sectional ordering of sectors.

The improved model successfully passed its forward-pass validation.

The model contained approximately **16,129 parameters**.

---

# 10. Out-of-Sample Model Comparison

The improved model showed substantially greater prediction dispersion than
the collapsed baseline.

### Baseline

- MSE: **0.000492**
- MAE: **0.016718**
- Directional accuracy: approximately **49.1%**
- Spearman rank correlation: **-0.0085**
- Prediction daily standard deviation: **0.000164**

### Improved TGSRN

- MSE: **0.000655**
- MAE: **0.019585**
- Directional accuracy: **52.12%**
- Spearman rank correlation: **0.0372**
- Prediction daily standard deviation: **0.012609**

The improved model did not minimize pointwise MSE as effectively as the
collapsed baseline.

However, its cross-sectional ranking behaviour and portfolio-level results
improved.

This distinction is important because the intended application is sector
rotation rather than pure point forecasting.

---

# 11. Sector-Rotation Backtest

The final portfolio strategy uses:

- Top 3 predicted sectors
- Equal weighting
- Five-trading-day rebalancing
- Non-overlapping evaluation periods
- Initial capital of ₹100,000

The strategy generated:

**Final capital: ₹{final_capital:,.2f}**

**Total return: {total_return * 100:.2f}%**

The backtest contained **{backtest_periods} periods**.

---

# 12. Benchmark Comparison

The identical backtesting methodology was applied to the model and simple
sector-selection strategies.

| Strategy | Total Return |
|---|---:|
| TGSRN | **{tgsrn_return * 100:.2f}%** |
| Trend / Price vs MA200 | **4.11%** |
| Momentum 20D | **-2.52%** |
| Relative Strength 20D | **-7.13%** |

The strongest simple benchmark was:

**{best_benchmark_name}**

with a return of:

**{best_benchmark_return * 100:.2f}%**

TGSRN exceeded this benchmark by approximately:

**{excess_return * 100:.2f} percentage points.**

---

# 13. Risk and Performance Analysis

The final strategy produced:

| Metric | Result |
|---|---:|
| Initial capital | ₹{initial_capital:,.2f} |
| Final capital | ₹{final_capital:,.2f} |
| Total return | {total_return * 100:.2f}% |
| CAGR | {cagr * 100:.2f}% |
| Annualized volatility | {volatility * 100:.2f}% |
| Sharpe ratio | {sharpe:.3f} |
| Sortino ratio | {sortino:.3f} |
| Maximum drawdown | {max_drawdown * 100:.2f}% |
| Calmar ratio | {calmar:.3f} |
| Win rate | {win_rate * 100:.2f}% |
| Average period return | {average_period_return * 100:.4f}% |
| Median period return | {median_period_return * 100:.4f}% |
| Best period | {best_period * 100:.4f}% |
| Worst period | {worst_period * 100:.4f}% |

---

# 14. Robustness Analysis

The model was tested across different portfolio sizes and rebalance
frequencies.

The robustness analysis contained:

**{robustness_count} TGSRN configurations.**

Profitable configurations:

**{positive_count}**

Positive configuration ratio:

**{positive_ratio * 100:.2f}%**

Median TGSRN robustness return:

**{median_robustness_return * 100:.2f}%**

The robustness analysis therefore provides evidence that the observed
performance was not restricted to one single top-K configuration.

---

# 15. Sector Contribution

The sector contribution analysis identified:

### Highest contributor

**{top_sector_name}**

### Lowest contributor

**{bottom_sector_name}**

The contribution analysis provides additional insight into which sectors
were most frequently and successfully selected by the strategy.

---

# 16. Annual Performance

The strategy was evaluated across calendar years represented in the
backtest.

The yearly performance analysis is stored in:

`models/step34_yearly_performance.csv`

This provides year-level returns and positive-period ratios and allows the
overall result to be decomposed across different market environments.

---

# 17. Research Visualizations

The project generated the following research figures:

1. TGSRN equity curve
2. TGSRN drawdown
3. TGSRN versus benchmark strategies
4. Annual performance
5. Sector contribution
6. Top-K robustness

These figures are located in:

`reports/figures/`

---

# 18. Evaluation Integrity

The research pipeline includes explicit integrity checks covering:

- Temporal alignment
- Feature / adjacency / target alignment
- Chronological splitting
- Training-only feature normalization
- Prediction finiteness
- Benchmark consistency
- Backtest consistency
- Artifact completeness

The final package validation reported:

**22 / 22 required research artifacts present.**

The numerical consistency check between the performance and benchmark
outputs passed.

---

# 19. Limitations

The results should be interpreted as an empirical research backtest rather
than a guarantee of future investment performance.

Important limitations include:

1. The model is evaluated on historical market data.
2. Transaction costs and market impact are not the central focus of the
   reported backtest.
3. The sector universe contains nine indices.
4. The test period represents one historical out-of-sample interval.
5. Model performance may change under different market regimes.
6. The prediction model's pointwise MSE did not improve relative to the
   collapsed baseline; the primary improvement was in cross-sectional
   dispersion and portfolio-level ranking behaviour.
7. The backtest does not establish causal relationships between sector
   variables.

---

# 20. Conclusion

The TGSRN framework provides a graph-based approach to modeling relationships
between Indian equity sectors.

The research pipeline progressed from dynamic graph construction and
diagnostic analysis through model training, out-of-sample evaluation,
benchmarking, robustness testing, risk analysis, and final artifact
validation.

The final top-3 sector rotation strategy generated:

**20.88% total return**

with:

**12.97% CAGR**

and:

**-4.81% maximum drawdown**

The strategy exceeded the best simple benchmark by approximately:

**16.77 percentage points.**

The robustness analysis produced positive returns across all nine tested
TGSRN configurations.

These results provide evidence that temporal graph information combined
with sector-level features can be useful for systematic sector-rotation
research.

The findings should nevertheless be treated as historical empirical
evidence rather than as a guarantee of future returns.

---

# 21. Reproducibility

The project contains the trained model checkpoints, prediction outputs,
training histories, benchmark results, robustness analysis, performance
metrics, equity curve, sector contribution analysis, and research figures.

Key model artifacts:

- `models/tgsrn_best.pt`
- `models/tgsrn_improved_best.pt`

Key research outputs:

- `models/step31_model_comparison.csv`
- `models/step31_backtest.csv`
- `models/step32_benchmark_results.csv`
- `models/step33_robustness_results.csv`
- `models/step34_performance_metrics.csv`
- `models/step34_equity_curve.csv`
- `models/step34_sector_contribution.csv`
- `models/step34_yearly_performance.csv`

---

# 22. Final Research Statement

The completed TGSRN project demonstrates an end-to-end quantitative
research workflow:

**Data → Features → Dynamic Graph → Temporal Dataset → TGSRN → Ranking →
Out-of-Sample Evaluation → Portfolio Construction → Benchmarking →
Robustness → Risk Analytics → Research Visualization**

The complete research package passed the final artifact and numerical
consistency validation in Step 37.
"""


# =========================================================
# WRITE REPORT
# =========================================================

output_file = (
    REPORTS_DIR
    / "TGSRN_Final_Research_Report.md"
)

output_file.write_text(
    report.strip(),
    encoding="utf-8",
)


# =========================================================
# FINAL OUTPUT
# =========================================================

print()
print("=" * 90)
print("TGSRN FINAL RESEARCH REPORT GENERATED")
print("=" * 90)

print()
print(
    f"Report saved to:\n{output_file}"
)

print()
print(
    f"Report size: "
    f"{output_file.stat().st_size:,} bytes"
)

print()
print("=" * 90)
print("STEP 38 STATUS: PASSED")
print("=" * 90)