"""
=========================================================
TGSRN STEP 32 — BENCHMARK STRATEGIES
=========================================================

Compare TGSRN against simple sector-ranking strategies:

1. Momentum 20D
2. Relative Strength 20D
3. Price vs MA200
4. TGSRN

All strategies use:

- Same test period
- Same sectors
- Same actual 5-day forward returns
- Same top-3 portfolio
- Same 5-day non-overlapping rebalance
- Same initial capital

=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

TOP_K = 3
HORIZON = 5
INITIAL_CAPITAL = 100000.0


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

IMPROVED_FILE = (
    PROJECT_ROOT
    / "models"
    / "improved_test_predictions.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "step32_benchmark_results.csv"
)

BACKTEST_FILE = (
    PROJECT_ROOT
    / "models"
    / "step32_benchmark_backtest.csv"
)


# =========================================================
# LOAD FEATURES
# =========================================================

def load_features():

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
        ["Date", "sector"]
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
# LOAD TGSRN PREDICTIONS
# =========================================================

def load_tgsrn():

    print(
        "\nLoading improved TGSRN predictions..."
    )

    df = pd.read_csv(
        IMPROVED_FILE
    )

    required = {
        "Date",
        "sector",
        "prediction",
        "actual",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:

        raise ValueError(
            "Improved prediction file "
            f"missing columns: {sorted(missing)}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    print(
        f"TGSRN rows: {len(df)}"
    )

    return df


# =========================================================
# CREATE TEST DATASET
# =========================================================

def build_test_dataset(
    data,
    tgsrn,
):

    print(
        "\nAligning benchmark features "
        "with TGSRN test observations..."
    )

    test_keys = tgsrn[
        [
            "Date",
            "sector",
        ]
    ].copy()

    merged = test_keys.merge(
        data,
        on=[
            "Date",
            "sector",
        ],
        how="left",
        validate="one_to_one",
    )

    merged = merged.merge(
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

    if len(merged) != len(tgsrn):

        raise ValueError(
            "Benchmark/test alignment failed."
        )

    required_features = [
        "momentum_20d",
        "relative_strength_20d",
        "price_vs_ma200",
    ]

    missing = [
        c
        for c in required_features
        if c not in merged.columns
    ]

    if missing:

        raise ValueError(
            "Missing benchmark features: "
            f"{missing}"
        )

    if merged[
        required_features
    ].isna().any().any():

        raise ValueError(
            "Benchmark features contain "
            "missing values."
        )

    return merged


# =========================================================
# BUILD MATRICES
# =========================================================

def build_matrix(
    data,
    column,
):

    matrix = (
        data
        .pivot(
            index="Date",
            columns="sector",
            values=column,
        )
        .sort_index()
    )

    return matrix


# =========================================================
# BACKTEST ONE STRATEGY
# =========================================================

def run_strategy(
    dates,
    scores,
    actual,
    strategy_name,
):

    capital = INITIAL_CAPITAL

    records = []

    selected_indices = range(
        0,
        len(dates),
        HORIZON,
    )

    for i in selected_indices:

        score = scores[i]

        realized = actual[i]

        if not np.isfinite(
            score
        ).all():

            continue

        ranking = np.argsort(
            score
        )

        top3 = ranking[-TOP_K:]

        bottom3 = ranking[:TOP_K]

        top3_return = np.mean(
            realized[top3]
        )

        bottom3_return = np.mean(
            realized[bottom3]
        )

        spread = (
            top3_return
            - bottom3_return
        )

        capital_before = capital

        capital *= (
            1
            + top3_return
        )

        records.append(
            {
                "Date": dates[i],
                "strategy": strategy_name,
                "top3_return": top3_return,
                "bottom3_return": bottom3_return,
                "long_short_spread": spread,
                "capital_before": capital_before,
                "capital_after": capital,
            }
        )

    result = pd.DataFrame(
        records
    )

    if result.empty:

        raise ValueError(
            f"No valid backtest observations "
            f"for {strategy_name}"
        )

    result[
        "cumulative_return"
    ] = (
        result["capital_after"]
        / INITIAL_CAPITAL
        - 1
    )

    return result


# =========================================================
# STRATEGY SUMMARY
# =========================================================

def summarize_backtest(
    backtest,
    strategy,
):

    return {
        "Strategy": strategy,

        "Backtest Periods": len(
            backtest
        ),

        "Average Top-3 Return": (
            backtest[
                "top3_return"
            ].mean()
        ),

        "Average Bottom-3 Return": (
            backtest[
                "bottom3_return"
            ].mean()
        ),

        "Average Long-Short Spread": (
            backtest[
                "long_short_spread"
            ].mean()
        ),

        "Positive Spread Ratio": (
            np.mean(
                backtest[
                    "long_short_spread"
                ] > 0
            )
            * 100
        ),

        "Final Capital": (
            backtest[
                "capital_after"
            ].iloc[-1]
        ),

        "Total Return": (
            backtest[
                "capital_after"
            ].iloc[-1]
            / INITIAL_CAPITAL
            - 1
        ),
    }


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 32 — "
        "BENCHMARK STRATEGIES"
    )
    print("=" * 90)

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    data = load_features()

    tgsrn = load_tgsrn()

    # -----------------------------------------------------
    # ALIGN
    # -----------------------------------------------------

    test = build_test_dataset(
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

    momentum = build_matrix(
        test,
        "momentum_20d",
    )

    relative_strength = build_matrix(
        test,
        "relative_strength_20d",
    )

    trend = build_matrix(
        test,
        "price_vs_ma200",
    )

    prediction = build_matrix(
        test,
        "prediction",
    )

    actual = build_matrix(
        test,
        "actual",
    )

    # Ensure identical ordering

    momentum = momentum.reindex(
        index=dates,
        columns=sectors,
    )

    relative_strength = (
        relative_strength.reindex(
            index=dates,
            columns=sectors,
        )
    )

    trend = trend.reindex(
        index=dates,
        columns=sectors,
    )

    prediction = prediction.reindex(
        index=dates,
        columns=sectors,
    )

    actual = actual.reindex(
        index=dates,
        columns=sectors,
    )

    # -----------------------------------------------------
    # SAFETY
    # -----------------------------------------------------

    matrices = {
        "Momentum": momentum,
        "Relative Strength": relative_strength,
        "Trend": trend,
        "TGSRN": prediction,
    }

    for name, matrix in matrices.items():

        if matrix.isna().any().any():

            raise ValueError(
                f"{name} matrix contains "
                "missing values."
            )

    if actual.isna().any().any():

        raise ValueError(
            "Actual return matrix contains "
            "missing values."
        )

    # -----------------------------------------------------
    # RUN BENCHMARKS
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "RUNNING IDENTICAL 5-DAY "
        "NON-OVERLAPPING BACKTESTS"
    )
    print("=" * 90)

    strategies = {
        "Momentum 20D": momentum,
        "Relative Strength 20D": relative_strength,
        "Trend / Price vs MA200": trend,
        "TGSRN": prediction,
    }

    all_backtests = []

    summaries = []

    for name, score_matrix in strategies.items():

        print(
            f"\nRunning: {name}"
        )

        bt = run_strategy(
            dates,
            score_matrix.to_numpy(),
            actual.to_numpy(),
            name,
        )

        summary = summarize_backtest(
            bt,
            name,
        )

        all_backtests.append(
            bt
        )

        summaries.append(
            summary
        )

    # -----------------------------------------------------
    # RESULTS
    # -----------------------------------------------------

    results = pd.DataFrame(
        summaries
    )

    results = results.sort_values(
        "Total Return",
        ascending=False,
    ).reset_index(
        drop=True
    )

    print()
    print("=" * 90)
    print(
        "STEP 32 — BENCHMARK RESULTS"
    )
    print("=" * 90)

    print(
        f"{'Strategy':<28}"
        f"{'Avg Top-3':>14}"
        f"{'Spread':>14}"
        f"{'Positive':>12}"
        f"{'Final Capital':>18}"
        f"{'Return':>12}"
    )

    print("-" * 98)

    for _, row in results.iterrows():

        print(
            f"{row['Strategy']:<28}"
            f"{row['Average Top-3 Return'] * 100:>13.4f}%"
            f"{row['Average Long-Short Spread'] * 100:>13.4f}%"
            f"{row['Positive Spread Ratio']:>11.2f}%"
            f"₹{row['Final Capital']:>16,.2f}"
            f"{row['Total Return'] * 100:>11.2f}%"
        )

    # -----------------------------------------------------
    # RANKING
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "STRATEGY RANKING"
    )
    print("=" * 90)

    for rank, (_, row) in enumerate(
        results.iterrows(),
        start=1,
    ):

        print(
            f"{rank}. "
            f"{row['Strategy']} "
            f"→ "
            f"{row['Total Return'] * 100:.2f}%"
        )

    # -----------------------------------------------------
    # TGSRN VS BEST SIMPLE BENCHMARK
    # -----------------------------------------------------

    simple_results = results[
        results["Strategy"]
        != "TGSRN"
    ]

    best_simple = (
        simple_results
        .iloc[0]
    )

    tgsrn_result = (
        results[
            results["Strategy"]
            == "TGSRN"
        ]
        .iloc[0]
    )

    excess_return = (
        tgsrn_result[
            "Total Return"
        ]
        -
        best_simple[
            "Total Return"
        ]
    )

    print()
    print("=" * 90)
    print(
        "TGSRN VS BEST SIMPLE BENCHMARK"
    )
    print("=" * 90)

    print(
        f"Best simple strategy: "
        f"{best_simple['Strategy']}"
    )

    print(
        f"Best simple return: "
        f"{best_simple['Total Return'] * 100:.2f}%"
    )

    print(
        f"TGSRN return: "
        f"{tgsrn_result['Total Return'] * 100:.2f}%"
    )

    print(
        f"TGSRN excess return: "
        f"{excess_return * 100:.2f}%"
    )

    print(
        f"TGSRN beats best simple benchmark: "
        f"{excess_return > 0}"
    )

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    all_backtests_df = pd.concat(
        all_backtests,
        ignore_index=True,
    )

    all_backtests_df.to_csv(
        BACKTEST_FILE,
        index=False,
    )

    print()
    print("=" * 90)

    print(
        "Benchmark results saved to:"
    )

    print(
        OUTPUT_FILE
    )

    print()

    print(
        "Benchmark backtest saved to:"
    )

    print(
        BACKTEST_FILE
    )

    print("=" * 90)

    print(
        "STEP 32 STATUS: PASSED"
    )

    print("=" * 90)