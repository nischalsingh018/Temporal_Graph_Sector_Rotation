"""
=========================================================
TGSRN STEP 33 — ROBUSTNESS ANALYSIS
=========================================================

Tests whether TGSRN sector-rotation performance is
robust to:

1. Top-K portfolio size
2. Rebalance frequency

Strategies:
    - TGSRN
    - Trend / Price vs MA200
    - Momentum 20D
    - Relative Strength 20D

Important:
    Uses the SAME out-of-sample test period.

No model retraining is performed.

=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

INITIAL_CAPITAL = 100000.0

TOP_K_VALUES = [
    1,
    2,
    3,
    4,
    5,
]

REBALANCE_VALUES = [
    1,
    5,
    10,
    20,
]


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sector_features_clean.csv"
)

TGSRN_FILE = (
    PROJECT_ROOT
    / "models"
    / "improved_test_predictions.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "step33_robustness_results.csv"
)


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    print(
        "Loading model-ready sector data..."
    )

    data = pd.read_csv(
        DATA_FILE
    )

    data["Date"] = pd.to_datetime(
        data["Date"]
    )

    data = data.sort_values(
        [
            "Date",
            "sector",
        ]
    )

    print(
        f"Rows: {len(data)}"
    )

    print(
        f"Sectors: "
        f"{data['sector'].nunique()}"
    )

    return data


# =========================================================
# LOAD TGSRN
# =========================================================

def load_tgsrn():

    print(
        "\nLoading improved TGSRN predictions..."
    )

    tgsrn = pd.read_csv(
        TGSRN_FILE
    )

    tgsrn["Date"] = pd.to_datetime(
        tgsrn["Date"]
    )

    required = {
        "Date",
        "sector",
        "prediction",
        "actual",
    }

    missing = (
        required
        - set(tgsrn.columns)
    )

    if missing:

        raise ValueError(
            "TGSRN file missing columns: "
            f"{sorted(missing)}"
        )

    print(
        f"TGSRN rows: {len(tgsrn)}"
    )

    return tgsrn


# =========================================================
# ALIGN TEST DATA
# =========================================================

def build_test_data(
    data,
    tgsrn,
):

    keys = tgsrn[
        [
            "Date",
            "sector",
        ]
    ]

    test = keys.merge(
        data,
        on=[
            "Date",
            "sector",
        ],
        how="left",
        validate="one_to_one",
    )

    test = test.merge(
        tgsrn[
            [
                "Date",
                "sector",
                "prediction",
                "actual",
            ]
        ],
        on=[
            "Date",
            "sector",
        ],
        how="left",
        validate="one_to_one",
    )

    if len(test) != len(tgsrn):

        raise ValueError(
            "Test alignment failed."
        )

    required_features = [
        "momentum_20d",
        "relative_strength_20d",
        "price_vs_ma200",
    ]

    for column in required_features:

        if column not in test.columns:

            raise ValueError(
                f"Missing feature: {column}"
            )

    return test


# =========================================================
# BUILD MATRIX
# =========================================================

def matrix(
    data,
    column,
    dates,
    sectors,
):

    result = (
        data
        .pivot(
            index="Date",
            columns="sector",
            values=column,
        )
        .reindex(
            index=dates,
            columns=sectors,
        )
    )

    if result.isna().any().any():

        raise ValueError(
            f"Missing values in {column} matrix."
        )

    return result.to_numpy()


# =========================================================
# BACKTEST
# =========================================================

def backtest(
    dates,
    scores,
    actual,
    top_k,
    rebalance,
):

    capital = INITIAL_CAPITAL

    periods = []

    for i in range(
        0,
        len(dates),
        rebalance,
    ):

        score = scores[i]

        realized = actual[i]

        if not (
            np.isfinite(score).all()
            and
            np.isfinite(realized).all()
        ):

            continue

        ranking = np.argsort(
            score
        )

        selected = ranking[
            -top_k:
        ]

        portfolio_return = np.mean(
            realized[selected]
        )

        capital_before = capital

        capital *= (
            1
            + portfolio_return
        )

        periods.append(
            {
                "Date": dates[i],
                "return": portfolio_return,
                "capital_before": capital_before,
                "capital_after": capital,
            }
        )

    if not periods:

        raise ValueError(
            "No valid backtest periods."
        )

    bt = pd.DataFrame(
        periods
    )

    total_return = (
        capital
        / INITIAL_CAPITAL
        - 1
    )

    positive_ratio = (
        np.mean(
            bt["return"] > 0
        )
        * 100
    )

    average_return = (
        bt["return"].mean()
    )

    volatility = (
        bt["return"].std()
    )

    if volatility > 0:

        sharpe = (
            average_return
            / volatility
            * np.sqrt(
                len(bt)
            )
        )

    else:

        sharpe = 0.0

    # -----------------------------------------------------
    # Maximum drawdown
    # -----------------------------------------------------

    equity = (
        bt["capital_after"]
    )

    running_max = (
        equity
        .cummax()
    )

    drawdown = (
        equity
        / running_max
        - 1
    )

    max_drawdown = (
        drawdown.min()
    )

    return {
        "periods": len(bt),
        "average_return": average_return,
        "positive_ratio": positive_ratio,
        "final_capital": capital,
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 33 — ROBUSTNESS ANALYSIS"
    )
    print("=" * 90)

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    data = load_data()

    tgsrn = load_tgsrn()

    # -----------------------------------------------------
    # ALIGN
    # -----------------------------------------------------

    test = build_test_data(
        data,
        tgsrn,
    )

    dates = sorted(
        test["Date"].unique()
    )

    sectors = sorted(
        test["sector"].unique()
    )

    print()
    print(
        f"Test dates: {len(dates)}"
    )

    print(
        f"Sectors: {len(sectors)}"
    )

    print(
        f"Date range: "
        f"{dates[0]} → {dates[-1]}"
    )

    # -----------------------------------------------------
    # MATRICES
    # -----------------------------------------------------

    strategies = {

        "TGSRN":
            matrix(
                test,
                "prediction",
                dates,
                sectors,
            ),

        "Trend / Price vs MA200":
            matrix(
                test,
                "price_vs_ma200",
                dates,
                sectors,
            ),

        "Momentum 20D":
            matrix(
                test,
                "momentum_20d",
                dates,
                sectors,
            ),

        "Relative Strength 20D":
            matrix(
                test,
                "relative_strength_20d",
                dates,
                sectors,
            ),
    }

    actual = matrix(
        test,
        "actual",
        dates,
        sectors,
    )

    # =====================================================
    # TEST 1 — TOP-K ROBUSTNESS
    # =====================================================

    print()
    print("=" * 90)
    print(
        "ROBUSTNESS TEST 1 — TOP-K"
    )
    print("=" * 90)

    print(
        "Fixed rebalance frequency: "
        "5 trading days"
    )

    records = []

    for strategy_name, scores in strategies.items():

        for top_k in TOP_K_VALUES:

            result = backtest(
                dates,
                scores,
                actual,
                top_k,
                5,
            )

            records.append(
                {
                    "test": "Top-K",
                    "strategy": strategy_name,
                    "top_k": top_k,
                    "rebalance": 5,
                    **result,
                }
            )

    topk_results = pd.DataFrame(
        records
    )

    for strategy_name in strategies:

        subset = topk_results[
            topk_results[
                "strategy"
            ]
            == strategy_name
        ]

        print()
        print(
            strategy_name
        )

        for _, row in subset.iterrows():

            print(
                f"Top-{int(row['top_k'])}: "
                f"{row['total_return'] * 100:.2f}% "
                f"| "
                f"Positive: "
                f"{row['positive_ratio']:.2f}% "
                f"| "
                f"Max DD: "
                f"{row['max_drawdown'] * 100:.2f}%"
            )

    # =====================================================
    # TEST 2 — REBALANCE ROBUSTNESS
    # =====================================================

    print()
    print("=" * 90)
    print(
        "ROBUSTNESS TEST 2 — REBALANCE FREQUENCY"
    )
    print("=" * 90)

    print(
        "Fixed portfolio size: Top-3"
    )

    records = []

    for strategy_name, scores in strategies.items():

        for rebalance in REBALANCE_VALUES:

            result = backtest(
                dates,
                scores,
                actual,
                3,
                rebalance,
            )

            records.append(
                {
                    "test": "Rebalance",
                    "strategy": strategy_name,
                    "top_k": 3,
                    "rebalance": rebalance,
                    **result,
                }
            )

    rebalance_results = pd.DataFrame(
        records
    )

    for strategy_name in strategies:

        subset = rebalance_results[
            rebalance_results[
                "strategy"
            ]
            == strategy_name
        ]

        print()
        print(
            strategy_name
        )

        for _, row in subset.iterrows():

            print(
                f"Every "
                f"{int(row['rebalance'])} day(s): "
                f"{row['total_return'] * 100:.2f}% "
                f"| "
                f"Positive: "
                f"{row['positive_ratio']:.2f}% "
                f"| "
                f"Sharpe: "
                f"{row['sharpe']:.2f} "
                f"| "
                f"Max DD: "
                f"{row['max_drawdown'] * 100:.2f}%"
            )

    # =====================================================
    # COMBINED RESULTS
    # =====================================================

    all_results = pd.concat(
        [
            topk_results,
            rebalance_results,
        ],
        ignore_index=True,
    )

    # -----------------------------------------------------
    # TGSRN ROBUSTNESS SUMMARY
    # -----------------------------------------------------

    tgsrn_results = all_results[
        all_results[
            "strategy"
        ]
        == "TGSRN"
    ]

    positive_cases = (
        tgsrn_results[
            "total_return"
        ]
        > 0
    ).sum()

    total_cases = len(
        tgsrn_results
    )

    positive_ratio = (
        positive_cases
        / total_cases
        * 100
    )

    median_return = (
        tgsrn_results[
            "total_return"
        ].median()
    )

    best_return = (
        tgsrn_results[
            "total_return"
        ].max()
    )

    worst_return = (
        tgsrn_results[
            "total_return"
        ].min()
    )

    # =====================================================
    # FINAL DIAGNOSTIC
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN ROBUSTNESS SUMMARY"
    )
    print("=" * 90)

    print(
        f"Configurations tested: "
        f"{total_cases}"
    )

    print(
        f"Configurations with positive return: "
        f"{positive_cases}"
    )

    print(
        f"Positive configuration ratio: "
        f"{positive_ratio:.2f}%"
    )

    print(
        f"Median TGSRN return: "
        f"{median_return * 100:.2f}%"
    )

    print(
        f"Best TGSRN return: "
        f"{best_return * 100:.2f}%"
    )

    print(
        f"Worst TGSRN return: "
        f"{worst_return * 100:.2f}%"
    )

    print()
    print(
        "Interpretation:"
    )

    if positive_ratio >= 75:

        print(
            "TGSRN demonstrates strong "
            "parameter robustness."
        )

    elif positive_ratio >= 50:

        print(
            "TGSRN demonstrates moderate "
            "parameter robustness."
        )

    else:

        print(
            "TGSRN performance is sensitive "
            "to portfolio configuration."
        )

    # =====================================================
    # SAVE
    # =====================================================

    all_results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print("=" * 90)

    print(
        "Robustness results saved to:"
    )

    print(
        OUTPUT_FILE
    )

    print("=" * 90)

    print(
        "STEP 33 STATUS: PASSED"
    )

    print("=" * 90)
    