"""
=========================================================
TGSRN STEP 37 — FINAL RESEARCH PACKAGE VALIDATION
=========================================================

Validates the completed TGSRN research artifacts.

This step does NOT:
    - retrain the model
    - modify model weights
    - modify predictions
    - modify backtests

It checks:
    1. Model artifacts
    2. Prediction files
    3. Backtest files
    4. Benchmark files
    5. Robustness files
    6. Performance analytics
    7. Research figures
    8. Final numerical consistency

=========================================================
"""

from pathlib import Path
import pandas as pd
import numpy as np


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


# =========================================================
# REQUIRED ARTIFACTS
# =========================================================

REQUIRED_FILES = [

    # Model
    MODELS_DIR / "tgsrn_best.pt",
    MODELS_DIR / "tgsrn_improved_best.pt",

    # Training
    MODELS_DIR / "training_history.csv",
    MODELS_DIR / "improved_training_history.csv",

    # Predictions
    MODELS_DIR / "test_predictions.csv",
    MODELS_DIR / "improved_test_predictions.csv",

    # Backtesting
    MODELS_DIR / "step31_model_comparison.csv",
    MODELS_DIR / "step31_backtest.csv",

    # Benchmarks
    MODELS_DIR / "step32_benchmark_results.csv",
    MODELS_DIR / "step32_benchmark_backtest.csv",

    # Robustness
    MODELS_DIR / "step33_robustness_results.csv",

    # Performance
    MODELS_DIR / "step34_performance_metrics.csv",
    MODELS_DIR / "step34_equity_curve.csv",
    MODELS_DIR / "step34_sector_contribution.csv",
    MODELS_DIR / "step34_yearly_performance.csv",

    # Diagnostics
    MODELS_DIR / "diagnostic_feature_stats.csv",

    # Figures
    FIGURES_DIR / "01_tgsrn_equity_curve.png",
    FIGURES_DIR / "02_tgsrn_drawdown.png",
    FIGURES_DIR / "03_tgsrn_vs_benchmarks.png",
    FIGURES_DIR / "04_tgsrn_annual_performance.png",
    FIGURES_DIR / "05_sector_contribution.png",
    FIGURES_DIR / "07_topk_robustness.png",
]


# =========================================================
# HELPERS
# =========================================================

def check_file(path):

    exists = path.exists()

    if exists:

        size = path.stat().st_size

        return True, size

    return False, 0


def find_column(
    df,
    candidates,
):

    mapping = {}

    for column in df.columns:

        key = (
            str(column)
            .strip()
            .lower()
            .replace("_", " ")
        )

        key = " ".join(
            key.split()
        )

        mapping[key] = column

    for candidate in candidates:

        key = (
            candidate
            .strip()
            .lower()
            .replace("_", " ")
        )

        key = " ".join(
            key.split()
        )

        if key in mapping:

            return mapping[key]

    return None


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 37 — "
        "FINAL RESEARCH PACKAGE VALIDATION"
    )
    print("=" * 90)

    # =====================================================
    # FILE VALIDATION
    # =====================================================

    print()
    print("=" * 90)
    print("ARTIFACT VALIDATION")
    print("=" * 90)

    missing = []
    present = []

    for path in REQUIRED_FILES:

        ok, size = check_file(path)

        if ok:

            present.append(path)

            print(
                f"✓ {path.relative_to(PROJECT_ROOT)} "
                f"({size:,} bytes)"
            )

        else:

            missing.append(path)

            print(
                f"✗ MISSING: "
                f"{path.relative_to(PROJECT_ROOT)}"
            )

    print("-" * 90)

    print(
        f"Required artifacts: "
        f"{len(REQUIRED_FILES)}"
    )

    print(
        f"Present: "
        f"{len(present)}"
    )

    print(
        f"Missing: "
        f"{len(missing)}"
    )

    # =====================================================
    # LOAD PERFORMANCE
    # =====================================================

    performance_file = (
        MODELS_DIR
        / "step34_performance_metrics.csv"
    )

    performance = pd.read_csv(
        performance_file
    )

    print()
    print("=" * 90)
    print("PERFORMANCE VALIDATION")
    print("=" * 90)

    required_performance = [
        "Initial Capital",
        "Final Capital",
        "Total Return",
        "CAGR",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Maximum Drawdown",
        "Calmar Ratio",
        "Win Rate",
    ]

    performance_ok = True

    for column in required_performance:

        if column in performance.columns:

            print(
                f"✓ {column}"
            )

        else:

            print(
                f"✗ Missing {column}"
            )

            performance_ok = False

    # =====================================================
    # BENCHMARK VALIDATION
    # =====================================================

    benchmark_file = (
        MODELS_DIR
        / "step32_benchmark_results.csv"
    )

    benchmark = pd.read_csv(
        benchmark_file
    )

    print()
    print("=" * 90)
    print("BENCHMARK VALIDATION")
    print("=" * 90)

    print(
        f"Strategies found: "
        f"{len(benchmark)}"
    )

    print()

    for _, row in benchmark.iterrows():

        strategy = row[
            "Strategy"
        ]

        total_return = float(
            row["Total Return"]
        )

        print(
            f"{strategy}: "
            f"{total_return * 100:.2f}%"
        )

    # =====================================================
    # EXCLUDE TGSRN TO FIND SIMPLE BENCHMARK
    # =====================================================

    simple_benchmarks = benchmark[
        benchmark[
            "Strategy"
        ].astype(str).str.upper()
        != "TGSRN"
    ].copy()

    simple_benchmarks = (
        simple_benchmarks
        .sort_values(
            "Total Return",
            ascending=False,
        )
    )

    best_simple = (
        simple_benchmarks.iloc[0]
    )

    best_simple_name = str(
        best_simple[
            "Strategy"
        ]
    )

    best_simple_return = float(
        best_simple[
            "Total Return"
        ]
    )

    tgsrn_row = benchmark[
        benchmark[
            "Strategy"
        ].astype(str).str.upper()
        == "TGSRN"
    ].iloc[0]

    tgsrn_benchmark_return = float(
        tgsrn_row[
            "Total Return"
        ]
    )

    excess_return = (
        tgsrn_benchmark_return
        - best_simple_return
    )

    print()
    print(
        f"Best simple benchmark: "
        f"{best_simple_name}"
    )

    print(
        f"Best simple benchmark return: "
        f"{best_simple_return * 100:.2f}%"
    )

    print(
        f"TGSRN return: "
        f"{tgsrn_benchmark_return * 100:.2f}%"
    )

    print(
        f"TGSRN excess return: "
        f"{excess_return * 100:.2f}%"
    )

    # =====================================================
    # ROBUSTNESS VALIDATION
    # =====================================================

    robustness_file = (
        MODELS_DIR
        / "step33_robustness_results.csv"
    )

    robustness = pd.read_csv(
        robustness_file
    )

    print()
    print("=" * 90)
    print("ROBUSTNESS VALIDATION")
    print("=" * 90)

    tgsrn_robustness = robustness[
        robustness[
            "strategy"
        ].astype(str).str.upper()
        == "TGSRN"
    ].copy()

    positive = (
        tgsrn_robustness[
            "total_return"
        ] > 0
    ).sum()

    total = len(
        tgsrn_robustness
    )

    ratio = (
        positive / total * 100
        if total > 0
        else 0
    )

    print(
        f"TGSRN configurations: "
        f"{total}"
    )

    print(
        f"Positive configurations: "
        f"{positive}"
    )

    print(
        f"Positive ratio: "
        f"{ratio:.2f}%"
    )

    # =====================================================
    # PREDICTION VALIDATION
    # =====================================================

    prediction_file = (
        MODELS_DIR
        / "improved_test_predictions.csv"
    )

    predictions = pd.read_csv(
        prediction_file
    )

    print()
    print("=" * 90)
    print("PREDICTION FILE VALIDATION")
    print("=" * 90)

    print(
        f"Prediction rows: "
        f"{len(predictions)}"
    )

    print(
        f"Prediction columns: "
        f"{len(predictions.columns)}"
    )

    finite_check = True

    numeric_columns = (
        predictions
        .select_dtypes(
            include=np.number
        )
        .columns
    )

    for column in numeric_columns:

        if not np.isfinite(
            predictions[column]
        ).all():

            finite_check = False

            print(
                f"✗ Non-finite values: "
                f"{column}"
            )

    if finite_check:

        print(
            "✓ All numeric prediction "
            "values are finite."
        )

    # =====================================================
    # EQUITY CURVE VALIDATION
    # =====================================================

    equity_file = (
        MODELS_DIR
        / "step34_equity_curve.csv"
    )

    equity = pd.read_csv(
        equity_file
    )

    print()
    print("=" * 90)
    print("EQUITY CURVE VALIDATION")
    print("=" * 90)

    capital_column = find_column(
        equity,
        [
            "capital_after",
            "capital after",
        ],
    )

    if capital_column is None:

        capital_column = find_column(
            equity,
            [
                "capital",
            ],
            required=False,
        )

    if capital_column is not None:

        capital = pd.to_numeric(
            equity[
                capital_column
            ],
            errors="coerce",
        )

        print(
            f"Equity observations: "
            f"{len(capital)}"
        )

        print(
            f"Starting capital: "
            f"₹{capital.iloc[0]:,.2f}"
        )

        print(
            f"Ending capital: "
            f"₹{capital.iloc[-1]:,.2f}"
        )

        print(
            f"Finite equity values: "
            f"{np.isfinite(capital).all()}"
        )

    # =====================================================
    # FINAL FIGURE CHECK
    # =====================================================

    print()
    print("=" * 90)
    print("RESEARCH FIGURE VALIDATION")
    print("=" * 90)

    figure_files = [
        FIGURES_DIR / "01_tgsrn_equity_curve.png",
        FIGURES_DIR / "02_tgsrn_drawdown.png",
        FIGURES_DIR / "03_tgsrn_vs_benchmarks.png",
        FIGURES_DIR / "04_tgsrn_annual_performance.png",
        FIGURES_DIR / "05_sector_contribution.png",
        FIGURES_DIR / "07_topk_robustness.png",
    ]

    figures_ok = True

    for figure in figure_files:

        if figure.exists():

            print(
                f"✓ {figure.name}"
            )

        else:

            print(
                f"✗ {figure.name}"
            )

            figures_ok = False

    # =====================================================
    # FINAL CONSISTENCY CHECK
    # =====================================================

    print()
    print("=" * 90)
    print("FINAL NUMERICAL CONSISTENCY")
    print("=" * 90)

    performance_return = float(
        performance.iloc[0][
            "Total Return"
        ]
    )

    performance_final_capital = float(
        performance.iloc[0][
            "Final Capital"
        ]
    )

    benchmark_difference = abs(
        performance_return
        - tgsrn_benchmark_return
    )

    print(
        f"Performance return: "
        f"{performance_return * 100:.2f}%"
    )

    print(
        f"Benchmark TGSRN return: "
        f"{tgsrn_benchmark_return * 100:.2f}%"
    )

    print(
        f"Return difference: "
        f"{benchmark_difference:.10f}"
    )

    return_consistent = (
        benchmark_difference
        < 1e-6
    )

    print(
        f"Return consistency: "
        f"{return_consistent}"
    )

    # =====================================================
    # FINAL STATUS
    # =====================================================

    print()
    print("=" * 90)
    print("STEP 37 FINAL STATUS")
    print("=" * 90)

    critical_checks = [
        len(missing) == 0,
        performance_ok,
        finite_check,
        figures_ok,
        return_consistent,
    ]

    if all(critical_checks):

        print(
            "STEP 37 STATUS: PASSED"
        )

        print()
        print(
            "All required research artifacts "
            "are present and numerically consistent."
        )

    else:

        print(
            "STEP 37 STATUS: REVIEW REQUIRED"
        )

        print()

        if missing:

            print(
                f"Missing artifacts: "
                f"{len(missing)}"
            )

        if not performance_ok:

            print(
                "Performance file has "
                "missing fields."
            )

        if not finite_check:

            print(
                "Prediction file contains "
                "non-finite values."
            )

        if not figures_ok:

            print(
                "One or more research figures "
                "are missing."
            )

        if not return_consistent:

            print(
                "Performance and benchmark "
                "returns are inconsistent."
            )

    print("=" * 90)