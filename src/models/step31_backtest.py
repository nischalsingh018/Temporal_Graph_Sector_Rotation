"""
=========================================================
TGSRN STEP 31
Evaluation Integrity + Sector Rotation Backtest

Handles:
    Baseline predictions:
        Wide format

    Improved predictions:
        Long format

Uses the SAME test observations for both models.

=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

HORIZON = 5
TOP_K = 3
INITIAL_CAPITAL = 100000.0


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

MODEL_DIR = (
    PROJECT_ROOT / "models"
)

BASELINE_FILE = (
    MODEL_DIR / "test_predictions.csv"
)

IMPROVED_FILE = (
    MODEL_DIR / "improved_test_predictions.csv"
)

OUTPUT_COMPARISON = (
    MODEL_DIR / "step31_model_comparison.csv"
)

OUTPUT_BACKTEST = (
    MODEL_DIR / "step31_backtest.csv"
)


# =========================================================
# LOAD BASELINE — WIDE FORMAT
# =========================================================

def load_baseline_predictions(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Baseline file not found:\n{path}"
        )

    df = pd.read_csv(path)

    if "Date" not in df.columns:
        raise ValueError(
            "Baseline file does not contain Date column."
        )

    df["Date"] = pd.to_datetime(df["Date"])

    records = []

    pred_columns = [
        c for c in df.columns
        if c.endswith("_pred")
    ]

    if not pred_columns:
        raise ValueError(
            "No *_pred columns found in baseline file."
        )

    for pred_col in pred_columns:

        sector = pred_col[:-5]

        actual_col = (
            f"{sector}_actual"
        )

        if actual_col not in df.columns:
            raise ValueError(
                f"Missing actual column for {sector}"
            )

        for _, row in df.iterrows():

            records.append(
                {
                    "Date": row["Date"],
                    "sector": sector,
                    "prediction": row[pred_col],
                    "actual": row[actual_col],
                }
            )

    result = pd.DataFrame(records)

    result["prediction"] = pd.to_numeric(
        result["prediction"],
        errors="coerce",
    )

    result["actual"] = pd.to_numeric(
        result["actual"],
        errors="coerce",
    )

    result = (
        result
        .sort_values(
            ["Date", "sector"]
        )
        .reset_index(drop=True)
    )

    return result


# =========================================================
# LOAD IMPROVED — LONG FORMAT
# =========================================================

def load_improved_predictions(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Improved file not found:\n{path}"
        )

    df = pd.read_csv(path)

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
            "Improved file missing columns: "
            f"{sorted(missing)}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    df["prediction"] = pd.to_numeric(
        df["prediction"],
        errors="coerce",
    )

    df["actual"] = pd.to_numeric(
        df["actual"],
        errors="coerce",
    )

    df = (
        df[
            [
                "Date",
                "sector",
                "prediction",
                "actual",
            ]
        ]
        .sort_values(
            ["Date", "sector"]
        )
        .reset_index(drop=True)
    )

    return df


# =========================================================
# INTEGRITY CHECK
# =========================================================

def validate_predictions(
    baseline,
    improved,
):

    baseline_keys = baseline[
        ["Date", "sector"]
    ].reset_index(drop=True)

    improved_keys = improved[
        ["Date", "sector"]
    ].reset_index(drop=True)

    if not baseline_keys.equals(
        improved_keys
    ):

        raise ValueError(
            "Baseline and improved "
            "Date-sector observations "
            "are not aligned."
        )

    baseline_actual = (
        baseline["actual"]
        .to_numpy()
    )

    improved_actual = (
        improved["actual"]
        .to_numpy()
    )

    if not np.allclose(
        baseline_actual,
        improved_actual,
    ):

        raise ValueError(
            "Actual targets differ between "
            "baseline and improved files."
        )

    if not np.isfinite(
        baseline["prediction"]
        .to_numpy()
    ).all():

        raise ValueError(
            "Baseline predictions contain "
            "non-finite values."
        )

    if not np.isfinite(
        improved["prediction"]
        .to_numpy()
    ).all():

        raise ValueError(
            "Improved predictions contain "
            "non-finite values."
        )

    if not np.isfinite(
        baseline_actual
    ).all():

        raise ValueError(
            "Actual values contain "
            "non-finite values."
        )


# =========================================================
# BUILD MATRICES
# =========================================================

def build_matrices(df):

    dates = sorted(
        df["Date"].unique()
    )

    sectors = sorted(
        df["sector"].unique()
    )

    prediction_matrix = (
        df.pivot(
            index="Date",
            columns="sector",
            values="prediction",
        )
        .reindex(
            index=dates,
            columns=sectors,
        )
    )

    actual_matrix = (
        df.pivot(
            index="Date",
            columns="sector",
            values="actual",
        )
        .reindex(
            index=dates,
            columns=sectors,
        )
    )

    if prediction_matrix.isna().any().any():

        raise ValueError(
            "Prediction matrix contains "
            "missing values."
        )

    if actual_matrix.isna().any().any():

        raise ValueError(
            "Actual matrix contains "
            "missing values."
        )

    return (
        dates,
        sectors,
        prediction_matrix.to_numpy(),
        actual_matrix.to_numpy(),
    )


# =========================================================
# SPEARMAN
# =========================================================

def calculate_spearman(
    predictions,
    actual,
):

    correlations = []

    for pred, true in zip(
        predictions,
        actual,
    ):

        pred_rank = (
            pd.Series(pred)
            .rank()
            .to_numpy()
        )

        true_rank = (
            pd.Series(true)
            .rank()
            .to_numpy()
        )

        if (
            np.std(pred_rank) == 0
            or
            np.std(true_rank) == 0
        ):
            continue

        corr = np.corrcoef(
            pred_rank,
            true_rank,
        )[0, 1]

        if np.isfinite(corr):
            correlations.append(corr)

    if not correlations:
        return 0.0

    return float(
        np.mean(correlations)
    )


# =========================================================
# MODEL METRICS
# =========================================================

def calculate_metrics(
    predictions,
    actual,
):

    mse = np.mean(
        (
            predictions
            - actual
        ) ** 2
    )

    mae = np.mean(
        np.abs(
            predictions
            - actual
        )
    )

    directional_accuracy = (
        np.mean(
            np.sign(predictions)
            ==
            np.sign(actual)
        )
        * 100
    )

    spearman = calculate_spearman(
        predictions,
        actual,
    )

    top_hits = 0
    bottom_hits = 0

    top3_returns = []
    bottom3_returns = []
    spreads = []

    for pred, true in zip(
        predictions,
        actual,
    ):

        order = np.argsort(pred)

        actual_order = np.argsort(true)

        if order[-1] == actual_order[-1]:
            top_hits += 1

        if order[0] == actual_order[0]:
            bottom_hits += 1

        top3 = order[-TOP_K:]
        bottom3 = order[:TOP_K]

        top_return = np.mean(
            true[top3]
        )

        bottom_return = np.mean(
            true[bottom3]
        )

        spread = (
            top_return
            - bottom_return
        )

        top3_returns.append(
            top_return
        )

        bottom3_returns.append(
            bottom_return
        )

        spreads.append(
            spread
        )

    n = len(predictions)

    prediction_std = np.mean(
        np.std(
            predictions,
            axis=1,
        )
    )

    prediction_range = np.mean(
        np.max(
            predictions,
            axis=1,
        )
        -
        np.min(
            predictions,
            axis=1,
        )
    )

    return {
        "MSE": mse,
        "MAE": mae,
        "Directional Accuracy": (
            directional_accuracy
        ),
        "Spearman": spearman,
        "Top-1 Hit Rate": (
            top_hits / n * 100
        ),
        "Bottom-1 Hit Rate": (
            bottom_hits / n * 100
        ),
        "Top-3 Average Return": (
            np.mean(top3_returns)
        ),
        "Bottom-3 Average Return": (
            np.mean(bottom3_returns)
        ),
        "Top-3 Bottom-3 Spread": (
            np.mean(spreads)
        ),
        "Positive Spread Ratio": (
            np.mean(
                np.array(spreads) > 0
            )
            * 100
        ),
        "Prediction Daily Std": (
            prediction_std
        ),
        "Prediction Daily Range": (
            prediction_range
        ),
    }


# =========================================================
# NON-OVERLAPPING BACKTEST
# =========================================================

def run_backtest(
    dates,
    predictions,
    actual,
    model_name,
):

    records = []

    capital = INITIAL_CAPITAL

    # Every 5th observation.
    # This avoids overlapping 5-day
    # forward-return windows.

    selected_indices = range(
        0,
        len(dates),
        HORIZON,
    )

    for i in selected_indices:

        pred = predictions[i]

        true = actual[i]

        order = np.argsort(pred)

        top3 = order[-TOP_K:]

        bottom3 = order[:TOP_K]

        long_return = np.mean(
            true[top3]
        )

        short_return = np.mean(
            true[bottom3]
        )

        spread = (
            long_return
            - short_return
        )

        capital_before = capital

        # Long-only strategy
        capital *= (
            1
            + long_return
        )

        records.append(
            {
                "Date": dates[i],
                "model": model_name,
                "long_top3_return": (
                    long_return
                ),
                "bottom3_return": (
                    short_return
                ),
                "long_short_spread": (
                    spread
                ),
                "capital_before": (
                    capital_before
                ),
                "capital_after": (
                    capital
                ),
            }
        )

    result = pd.DataFrame(
        records
    )

    result[
        "cumulative_return"
    ] = (
        result["capital_after"]
        / INITIAL_CAPITAL
        - 1
    )

    summary = {
        "Model": model_name,
        "Backtest periods": len(result),
        "Average Top-3 Return": (
            result[
                "long_top3_return"
            ].mean()
        ),
        "Average Long-Short Spread": (
            result[
                "long_short_spread"
            ].mean()
        ),
        "Positive Spread Ratio": (
            np.mean(
                result[
                    "long_short_spread"
                ] > 0
            )
            * 100
        ),
        "Final Capital": (
            capital
        ),
        "Total Strategy Return": (
            capital
            / INITIAL_CAPITAL
            - 1
        ),
    }

    return (
        result,
        summary,
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 31 — "
        "EVALUATION INTEGRITY + BACKTEST"
    )
    print("=" * 90)

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    print()
    print(
        "Loading saved baseline predictions..."
    )

    baseline = load_baseline_predictions(
        BASELINE_FILE
    )

    print(
        f"Baseline rows: "
        f"{len(baseline)}"
    )

    print(
        f"Baseline sectors: "
        f"{baseline['sector'].nunique()}"
    )

    print()
    print(
        "Loading saved improved predictions..."
    )

    improved = load_improved_predictions(
        IMPROVED_FILE
    )

    print(
        f"Improved rows: "
        f"{len(improved)}"
    )

    print(
        f"Improved sectors: "
        f"{improved['sector'].nunique()}"
    )

    # -----------------------------------------------------
    # INTEGRITY
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "PREDICTION INTEGRITY CHECK"
    )
    print("=" * 90)

    validate_predictions(
        baseline,
        improved,
    )

    print(
        "Date-sector observations aligned: True"
    )

    print(
        "Actual targets identical: True"
    )

    print(
        "Baseline predictions finite: True"
    )

    print(
        "Improved predictions finite: True"
    )

    # -----------------------------------------------------
    # MATRICES
    # -----------------------------------------------------

    (
        dates,
        sectors,
        baseline_predictions,
        actual,
    ) = build_matrices(
        baseline
    )

    (
        improved_dates,
        improved_sectors,
        improved_predictions,
        improved_actual,
    ) = build_matrices(
        improved
    )

    if dates != improved_dates:
        raise ValueError(
            "Date ranges do not match."
        )

    if sectors != improved_sectors:
        raise ValueError(
            "Sector ordering does not match."
        )

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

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
    # METRICS
    # -----------------------------------------------------

    baseline_metrics = calculate_metrics(
        baseline_predictions,
        actual,
    )

    improved_metrics = calculate_metrics(
        improved_predictions,
        actual,
    )

    print()
    print("=" * 90)
    print(
        "BASELINE vs IMPROVED — "
        "CONTROLLED COMPARISON"
    )
    print("=" * 90)

    print(
        f"{'Metric':<32}"
        f"{'Baseline':>15}"
        f"{'Improved':>15}"
        f"{'Change':>15}"
    )

    print("-" * 80)

    percentage_metrics = {
        "Directional Accuracy",
        "Top-1 Hit Rate",
        "Bottom-1 Hit Rate",
        "Positive Spread Ratio",
    }

    return_metrics = {
        "Top-3 Average Return",
        "Bottom-3 Average Return",
        "Top-3 Bottom-3 Spread",
    }

    for metric in baseline_metrics:

        b = baseline_metrics[metric]

        im = improved_metrics[metric]

        change = im - b

        if metric in percentage_metrics:

            print(
                f"{metric:<32}"
                f"{b:>14.2f}%"
                f"{im:>14.2f}%"
                f"{change:>14.2f}%"
            )

        elif metric in return_metrics:

            print(
                f"{metric:<32}"
                f"{b * 100:>14.4f}%"
                f"{im * 100:>14.4f}%"
                f"{change * 100:>14.4f}%"
            )

        else:

            print(
                f"{metric:<32}"
                f"{b:>15.6f}"
                f"{im:>15.6f}"
                f"{change:>15.6f}"
            )

    # -----------------------------------------------------
    # BACKTEST
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "NON-OVERLAPPING 5-DAY "
        "SECTOR ROTATION BACKTEST"
    )
    print("=" * 90)

    print(
        "Strategy: Equal-weight top-3 predicted sectors"
    )

    print(
        "Rebalance: Every 5 trading days"
    )

    print(
        f"Initial capital: "
        f"₹{INITIAL_CAPITAL:,.0f}"
    )

    (
        baseline_bt,
        baseline_summary,
    ) = run_backtest(
        dates,
        baseline_predictions,
        actual,
        "Baseline",
    )

    (
        improved_bt,
        improved_summary,
    ) = run_backtest(
        dates,
        improved_predictions,
        actual,
        "Improved",
    )

    print()
    print(
        f"{'Metric':<35}"
        f"{'Baseline':>18}"
        f"{'Improved':>18}"
    )

    print("-" * 75)

    print(
        f"{'Backtest periods':<35}"
        f"{baseline_summary['Backtest periods']:>18}"
        f"{improved_summary['Backtest periods']:>18}"
    )

    print(
        f"{'Average Top-3 Return':<35}"
        f"{baseline_summary['Average Top-3 Return'] * 100:>17.4f}%"
        f"{improved_summary['Average Top-3 Return'] * 100:>17.4f}%"
    )

    print(
        f"{'Average Long-Short Spread':<35}"
        f"{baseline_summary['Average Long-Short Spread'] * 100:>17.4f}%"
        f"{improved_summary['Average Long-Short Spread'] * 100:>17.4f}%"
    )

    print(
        f"{'Positive Spread Ratio':<35}"
        f"{baseline_summary['Positive Spread Ratio']:>17.2f}%"
        f"{improved_summary['Positive Spread Ratio']:>17.2f}%"
    )

    print(
        f"{'Final Capital':<35}"
        f"₹{baseline_summary['Final Capital']:>16,.2f}"
        f"₹{improved_summary['Final Capital']:>16,.2f}"
    )

    print(
        f"{'Total Strategy Return':<35}"
        f"{baseline_summary['Total Strategy Return'] * 100:>17.2f}%"
        f"{improved_summary['Total Strategy Return'] * 100:>17.2f}%"
    )

    # -----------------------------------------------------
    # SAVE MODEL COMPARISON
    # -----------------------------------------------------

    comparison_records = []

    for metric in baseline_metrics:

        comparison_records.append(
            {
                "metric": metric,
                "baseline": baseline_metrics[
                    metric
                ],
                "improved": improved_metrics[
                    metric
                ],
                "change": (
                    improved_metrics[
                        metric
                    ]
                    -
                    baseline_metrics[
                        metric
                    ]
                ),
            }
        )

    comparison_df = pd.DataFrame(
        comparison_records
    )

    comparison_df.to_csv(
        OUTPUT_COMPARISON,
        index=False,
    )

    # -----------------------------------------------------
    # SAVE BACKTEST
    # -----------------------------------------------------

    backtest_df = pd.concat(
        [
            baseline_bt,
            improved_bt,
        ],
        ignore_index=True,
    )

    backtest_df.to_csv(
        OUTPUT_BACKTEST,
        index=False,
    )

    # -----------------------------------------------------
    # DIAGNOSTICS
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "STEP 31 DIAGNOSTIC SUMMARY"
    )
    print("=" * 90)

    print(
        "MSE improved:",
        improved_metrics["MSE"]
        < baseline_metrics["MSE"],
    )

    print(
        "Rank correlation improved:",
        improved_metrics["Spearman"]
        > baseline_metrics["Spearman"],
    )

    print(
        "Top-3 / Bottom-3 spread improved:",
        improved_metrics[
            "Top-3 Bottom-3 Spread"
        ]
        >
        baseline_metrics[
            "Top-3 Bottom-3 Spread"
        ],
    )

    print(
        "Positive spread ratio improved:",
        improved_metrics[
            "Positive Spread Ratio"
        ]
        >
        baseline_metrics[
            "Positive Spread Ratio"
        ],
    )

    print("-" * 90)

    print(
        "Model comparison saved to:"
    )

    print(
        OUTPUT_COMPARISON
    )

    print()

    print(
        "Backtest saved to:"
    )

    print(
        OUTPUT_BACKTEST
    )

    print("=" * 90)

    if (
        OUTPUT_COMPARISON.exists()
        and OUTPUT_BACKTEST.exists()
    ):

        print(
            "STEP 31 STATUS: PASSED"
        )

    else:

        print(
            "STEP 31 STATUS: FAILED"
        )

    print("=" * 90)