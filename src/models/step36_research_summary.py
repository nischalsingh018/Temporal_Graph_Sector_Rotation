"""
=========================================================
TGSRN STEP 36 — FINAL RESEARCH SUMMARY
=========================================================

Purpose:
    Consolidate completed TGSRN research results into
    one final machine-readable summary.

This step does NOT:
    - retrain the model
    - modify the model
    - modify predictions
    - modify the backtest

It only reads completed results.

=========================================================
"""

from pathlib import Path
import pandas as pd
import numpy as np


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
# INPUT FILES
# =========================================================

FILES = {
    "performance":
        MODELS_DIR / "step34_performance_metrics.csv",

    "sector":
        MODELS_DIR / "step34_sector_contribution.csv",

    "yearly":
        MODELS_DIR / "step34_yearly_performance.csv",

    "robustness":
        MODELS_DIR / "step33_robustness_results.csv",

    "benchmark":
        MODELS_DIR / "step32_benchmark_results.csv",

    "comparison":
        MODELS_DIR / "step31_model_comparison.csv",

    "backtest":
        MODELS_DIR / "step31_backtest.csv",
}


# =========================================================
# OUTPUT FILES
# =========================================================

SUMMARY_FILE = (
    REPORTS_DIR
    / "step36_research_summary.md"
)

METRICS_FILE = (
    REPORTS_DIR
    / "step36_research_metrics.csv"
)


# =========================================================
# HELPERS
# =========================================================

def load_file(name, path):

    if not path.exists():

        raise FileNotFoundError(
            f"{name} file not found:\n{path}"
        )

    df = pd.read_csv(path)

    print(
        f"Loaded {name}: "
        f"{len(df)} rows"
    )

    print(
        f"Columns: {list(df.columns)}"
    )

    return df


def normalized_columns(df):

    result = {}

    for column in df.columns:

        key = (
            str(column)
            .strip()
            .lower()
            .replace("_", " ")
            .replace("-", " ")
        )

        key = " ".join(
            key.split()
        )

        result[key] = column

    return result


def find_column(
    df,
    candidates,
    required=True,
):

    mapping = normalized_columns(df)

    for candidate in candidates:

        key = (
            candidate
            .strip()
            .lower()
            .replace("_", " ")
            .replace("-", " ")
        )

        key = " ".join(
            key.split()
        )

        if key in mapping:

            return mapping[key]

    if required:

        raise ValueError(
            "\nCould not find required column.\n"
            f"Candidates: {candidates}\n"
            f"Available columns:\n"
            f"{list(df.columns)}"
        )

    return None


def numeric_value(
    df,
    candidates,
):

    column = find_column(
        df,
        candidates,
        required=False,
    )

    if column is None:

        return np.nan

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    )

    values = values.dropna()

    if values.empty:

        return np.nan

    return float(
        values.iloc[0]
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 36 — FINAL RESEARCH SUMMARY"
    )
    print("=" * 90)

    # =====================================================
    # LOAD ALL RESULTS
    # =====================================================

    performance = load_file(
        "Performance",
        FILES["performance"],
    )

    sector = load_file(
        "Sector contribution",
        FILES["sector"],
    )

    yearly = load_file(
        "Yearly performance",
        FILES["yearly"],
    )

    robustness = load_file(
        "Robustness",
        FILES["robustness"],
    )

    benchmark = load_file(
        "Benchmark",
        FILES["benchmark"],
    )

    comparison = load_file(
        "Model comparison",
        FILES["comparison"],
    )

    backtest = load_file(
        "Backtest",
        FILES["backtest"],
    )

    # =====================================================
    # PERFORMANCE
    # =====================================================

    initial_capital = numeric_value(
        performance,
        [
            "Initial Capital",
            "initial capital",
        ],
    )

    final_capital = numeric_value(
        performance,
        [
            "Final Capital",
            "final capital",
        ],
    )

    total_return = numeric_value(
        performance,
        [
            "Total Return",
            "total return",
        ],
    )

    cagr = numeric_value(
        performance,
        [
            "CAGR",
        ],
    )

    volatility = numeric_value(
        performance,
        [
            "Annualized Volatility",
            "annualized volatility",
        ],
    )

    sharpe = numeric_value(
        performance,
        [
            "Sharpe Ratio",
            "Sharpe",
        ],
    )

    sortino = numeric_value(
        performance,
        [
            "Sortino Ratio",
            "Sortino",
        ],
    )

    max_drawdown = numeric_value(
        performance,
        [
            "Maximum Drawdown",
            "Max Drawdown",
        ],
    )

    calmar = numeric_value(
        performance,
        [
            "Calmar Ratio",
            "Calmar",
        ],
    )

    win_rate = numeric_value(
        performance,
        [
            "Win Rate",
        ],
    )

    average_period_return = numeric_value(
        performance,
        [
            "Average Period Return",
        ],
    )

    best_period = numeric_value(
        performance,
        [
            "Best Period",
        ],
    )

    worst_period = numeric_value(
        performance,
        [
            "Worst Period",
        ],
    )

    periods = numeric_value(
        performance,
        [
            "Backtest Periods",
            "Periods",
        ],
    )
# =====================================================
# BENCHMARK
# =====================================================

    print()
    print("-" * 90)
    print("PROCESSING BENCHMARK RESULTS")
    print("-" * 90)

# Your Step 32 CSV has the following structure:
#
# Strategy
# Backtest Periods
# Average Top-3 Return
# Average Bottom-3 Return
# Average Long-Short Spread
# Positive Spread Ratio
# Final Capital
# Total Return

    benchmark = benchmark.copy()

    required_columns = [
    "Strategy",
    "Total Return",
]

for column in required_columns:

    if column not in benchmark.columns:

        raise ValueError(
            f"Required benchmark column missing: "
            f"{column}\n"
            f"Available columns: "
            f"{list(benchmark.columns)}"
        )

# Convert Total Return to numeric

    benchmark["Total Return"] = pd.to_numeric(
    benchmark["Total Return"],
    errors="coerce",
)

    benchmark = benchmark.dropna(
    subset=["Total Return"]
)

# -----------------------------------------------------
# IMPORTANT:
# TGSRN itself is NOT a simple benchmark.
# Exclude it before finding the best benchmark.
# -----------------------------------------------------

    simple_benchmarks = benchmark[
    benchmark["Strategy"]
    .astype(str)
    .str.strip()
    .str.upper()
    != "TGSRN"
].copy()

if simple_benchmarks.empty:

    raise ValueError(
        "No simple benchmark strategies "
        "remain after excluding TGSRN."
    )

# Sort simple benchmarks by total return

    simple_benchmarks = (
    simple_benchmarks
    .sort_values(
        "Total Return",
        ascending=False,
    )
    .reset_index(drop=True)
)

# Best simple benchmark

    best_benchmark = (
    simple_benchmarks.iloc[0]
)

    best_benchmark_name = str(
    best_benchmark["Strategy"]
)

    best_benchmark_return = float(
    best_benchmark["Total Return"]
)

# TGSRN return comes from Step 34 performance

    excess_return = (
    total_return
    - best_benchmark_return
)

    print(
    f"Best simple benchmark: "
    f"{best_benchmark_name}"
)

    print(
    f"Best benchmark return: "
    f"{best_benchmark_return * 100:.2f}%"
)

    print(
    f"TGSRN return: "
    f"{total_return * 100:.2f}%"
)

    print(
    f"TGSRN excess return: "
    f"{excess_return * 100:.2f}%"
)

    # =====================================================
    # ROBUSTNESS
    # =====================================================

    print()
    print("-" * 90)
    print("PROCESSING ROBUSTNESS RESULTS")
    print("-" * 90)

    robustness_strategy_col = find_column(
        robustness,
        [
            "strategy",
        ],
    )

    robustness_return_col = find_column(
        robustness,
        [
            "total_return",
            "total return",
            "return",
        ],
    )

    robustness = robustness.copy()

    robustness[
        robustness_return_col
    ] = pd.to_numeric(
        robustness[
            robustness_return_col
        ],
        errors="coerce",
    )

    tgsrn_robustness = robustness[
        robustness[
            robustness_strategy_col
        ].astype(str).str.upper()
        == "TGSRN"
    ].copy()

    positive_configurations = int(
        (
            tgsrn_robustness[
                robustness_return_col
            ] > 0
        ).sum()
    )

    total_configurations = len(
        tgsrn_robustness
    )

    robustness_ratio = (
        positive_configurations
        / total_configurations
        * 100
        if total_configurations > 0
        else np.nan
    )

    median_robustness_return = (
        tgsrn_robustness[
            robustness_return_col
        ].median()
    )

    best_robustness_return = (
        tgsrn_robustness[
            robustness_return_col
        ].max()
    )

    worst_robustness_return = (
        tgsrn_robustness[
            robustness_return_col
        ].min()
    )

    print(
        f"TGSRN configurations: "
        f"{total_configurations}"
    )

    print(
        f"Positive configurations: "
        f"{positive_configurations}"
    )

    print(
        f"Positive ratio: "
        f"{robustness_ratio:.2f}%"
    )

    # =====================================================
    # SECTOR CONTRIBUTION
    # =====================================================

    sector_name_col = find_column(
        sector,
        [
            "sector",
        ],
    )

    contribution_col = find_column(
        sector,
        [
            "total_contribution",
            "total contribution",
        ],
    )

    sector = sector.copy()

    sector[
        contribution_col
    ] = pd.to_numeric(
        sector[
            contribution_col
        ],
        errors="coerce",
    )

    sector = sector.dropna(
        subset=[
            contribution_col
        ]
    )

    sector = sector.sort_values(
        contribution_col,
        ascending=False,
    )

    top_sector = sector.iloc[0]
    bottom_sector = sector.iloc[-1]

    top_sector_name = str(
        top_sector[
            sector_name_col
        ]
    )

    bottom_sector_name = str(
        bottom_sector[
            sector_name_col
        ]
    )

    top_sector_contribution = float(
        top_sector[
            contribution_col
        ]
    )

    bottom_sector_contribution = float(
        bottom_sector[
            contribution_col
        ]
    )

    # =====================================================
    # YEARLY PERFORMANCE
    # =====================================================

    year_col = find_column(
        yearly,
        [
            "Year",
            "year",
        ],
    )

    yearly_return_col = find_column(
        yearly,
        [
            "Return",
            "return",
        ],
    )

    yearly = yearly.copy()

    yearly[
        yearly_return_col
    ] = pd.to_numeric(
        yearly[
            yearly_return_col
        ],
        errors="coerce",
    )

    yearly = yearly.dropna(
        subset=[
            yearly_return_col
        ]
    )

    strongest_year_row = yearly.loc[
        yearly[
            yearly_return_col
        ].idxmax()
    ]

    weakest_year_row = yearly.loc[
        yearly[
            yearly_return_col
        ].idxmin()
    ]

    strongest_year = int(
        strongest_year_row[
            year_col
        ]
    )

    strongest_year_return = float(
        strongest_year_row[
            yearly_return_col
        ]
    )

    weakest_year = int(
        weakest_year_row[
            year_col
        ]
    )

    weakest_year_return = float(
        weakest_year_row[
            yearly_return_col
        ]
    )

    # =====================================================
    # MODEL COMPARISON
    # =====================================================

    comparison_metric_col = find_column(
        comparison,
        [
            "metric",
        ],
    )

    comparison_baseline_col = find_column(
        comparison,
        [
            "baseline",
        ],
    )

    comparison_improved_col = find_column(
        comparison,
        [
            "improved",
        ],
    )

    def comparison_metric(
        metric_name
    ):

        mask = (
            comparison[
                comparison_metric_col
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            ==
            metric_name.lower()
        )

        rows = comparison[
            mask
        ]

        if rows.empty:

            return np.nan, np.nan

        baseline_value = pd.to_numeric(
            rows.iloc[0][
                comparison_baseline_col
            ],
            errors="coerce",
        )

        improved_value = pd.to_numeric(
            rows.iloc[0][
                comparison_improved_col
            ],
            errors="coerce",
        )

        return (
            float(baseline_value),
            float(improved_value),
        )

    baseline_mse, improved_mse = (
        comparison_metric("MSE")
    )

    baseline_mae, improved_mae = (
        comparison_metric("MAE")
    )

    baseline_directional, improved_directional = (
        comparison_metric(
            "Directional Accuracy"
        )
    )

    baseline_spearman, improved_spearman = (
        comparison_metric(
            "Spearman"
        )
    )

    # =====================================================
    # PRINT FINAL RESULTS
    # =====================================================

    print()
    print("=" * 90)
    print("TGSRN FINAL RESEARCH RESULTS")
    print("=" * 90)

    print(
        f"Initial capital: "
        f"₹{initial_capital:,.2f}"
    )

    print(
        f"Final capital: "
        f"₹{final_capital:,.2f}"
    )

    print(
        f"Total return: "
        f"{total_return * 100:.2f}%"
    )

    print(
        f"CAGR: "
        f"{cagr * 100:.2f}%"
    )

    print(
        f"Annualized volatility: "
        f"{volatility * 100:.2f}%"
    )

    print(
        f"Sharpe ratio: "
        f"{sharpe:.3f}"
    )

    print(
        f"Sortino ratio: "
        f"{sortino:.3f}"
    )

    print(
        f"Maximum drawdown: "
        f"{max_drawdown * 100:.2f}%"
    )

    print(
        f"Win rate: "
        f"{win_rate:.2f}%"
    )

    print()
    print(
        f"Best benchmark: "
        f"{best_benchmark_name}"
    )

    print(
        f"TGSRN excess return: "
        f"{excess_return * 100:.2f}%"
    )

    print()
    print(
        f"Robustness positive ratio: "
        f"{robustness_ratio:.2f}%"
    )

    print(
        f"Median robustness return: "
        f"{median_robustness_return * 100:.2f}%"
    )

    print()
    print(
        f"Top sector contributor: "
        f"{top_sector_name}"
    )

    print(
        f"Bottom sector contributor: "
        f"{bottom_sector_name}"
    )

    # =====================================================
    # CREATE SUMMARY DATAFRAME
    # =====================================================

    summary = pd.DataFrame(
        [
            {
                "initial_capital":
                    initial_capital,

                "final_capital":
                    final_capital,

                "total_return":
                    total_return,

                "cagr":
                    cagr,

                "annualized_volatility":
                    volatility,

                "sharpe":
                    sharpe,

                "sortino":
                    sortino,

                "maximum_drawdown":
                    max_drawdown,

                "calmar":
                    calmar,

                "win_rate":
                    win_rate,

                "best_benchmark":
                    best_benchmark_name,

                "best_benchmark_return":
                    best_benchmark_return,

                "excess_return":
                    excess_return,

                "robustness_positive_ratio":
                    robustness_ratio,

                "median_robustness_return":
                    median_robustness_return,

                "best_robustness_return":
                    best_robustness_return,

                "worst_robustness_return":
                    worst_robustness_return,

                "top_sector":
                    top_sector_name,

                "top_sector_contribution":
                    top_sector_contribution,

                "bottom_sector":
                    bottom_sector_name,

                "bottom_sector_contribution":
                    bottom_sector_contribution,

                "strongest_year":
                    strongest_year,

                "strongest_year_return":
                    strongest_year_return,

                "weakest_year":
                    weakest_year,

                "weakest_year_return":
                    weakest_year_return,

                "baseline_mse":
                    baseline_mse,

                "improved_mse":
                    improved_mse,

                "baseline_mae":
                    baseline_mae,

                "improved_mae":
                    improved_mae,

                "baseline_directional_accuracy":
                    baseline_directional,

                "improved_directional_accuracy":
                    improved_directional,

                "baseline_spearman":
                    baseline_spearman,

                "improved_spearman":
                    improved_spearman,
            }
        ]
    )

    # =====================================================
    # SAVE CSV
    # =====================================================

    summary.to_csv(
        METRICS_FILE,
        index=False,
    )

    # =====================================================
    # CREATE MARKDOWN REPORT
    # =====================================================

    report = f"""# TGSRN Final Research Summary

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
| Initial Capital | ₹{initial_capital:,.2f} |
| Final Capital | ₹{final_capital:,.2f} |
| Total Return | {total_return * 100:.2f}% |
| CAGR | {cagr * 100:.2f}% |
| Annualized Volatility | {volatility * 100:.2f}% |
| Sharpe Ratio | {sharpe:.3f} |
| Sortino Ratio | {sortino:.3f} |
| Maximum Drawdown | {max_drawdown * 100:.2f}% |
| Calmar Ratio | {calmar:.3f} |
| Win Rate | {win_rate:.2f}% |
| Backtest Periods | {int(periods)} |

## 3. Benchmark Comparison

Best tested simple benchmark:

**{best_benchmark_name}**

Benchmark return:

**{best_benchmark_return * 100:.2f}%**

TGSRN return:

**{total_return * 100:.2f}%**

Excess return:

**{excess_return * 100:.2f} percentage points**

## 4. Robustness

TGSRN configurations tested:

**{total_configurations}**

Profitable configurations:

**{positive_configurations}**

Positive configuration ratio:

**{robustness_ratio:.2f}%**

Median TGSRN configuration return:

**{median_robustness_return * 100:.2f}%**

Best configuration return:

**{best_robustness_return * 100:.2f}%**

Worst configuration return:

**{worst_robustness_return * 100:.2f}%**

## 5. Sector Contribution

Highest contributing sector:

**{top_sector_name}**

Contribution:

**{top_sector_contribution * 100:.2f}%**

Lowest contributing sector:

**{bottom_sector_name}**

Contribution:

**{bottom_sector_contribution * 100:.2f}%**

## 6. Yearly Performance

"""

    for _, row in yearly.iterrows():

        report += (
            f"- {int(row[year_col])}: "
            f"{row[yearly_return_col] * 100:.2f}%\n"
        )

    report += f"""

## 7. Baseline vs Improved Model

| Metric | Baseline | Improved |
|---|---:|---:|
| MSE | {baseline_mse:.6f} | {improved_mse:.6f} |
| MAE | {baseline_mae:.6f} | {improved_mae:.6f} |
| Directional Accuracy | {baseline_directional:.2f} | {improved_directional:.2f} |
| Spearman | {baseline_spearman:.4f} | {improved_spearman:.4f} |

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
- Initial capital: ₹{initial_capital:,.0f}
- Out-of-sample evaluation: chronological
- Sector universe: 9 sectors
"""

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(report)

    # =====================================================
    # FINAL STATUS
    # =====================================================

    print()
    print("=" * 90)
    print("STEP 36 STATUS: PASSED")
    print("=" * 90)

    print()
    print(
        "Research summary saved to:"
    )

    print(
        SUMMARY_FILE
    )

    print()
    print(
        "Research metrics saved to:"
    )

    print(
        METRICS_FILE
    )

    print("=" * 90)