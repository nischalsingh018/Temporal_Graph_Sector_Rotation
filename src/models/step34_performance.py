"""
=========================================================
TGSRN STEP 34 — PERFORMANCE & RISK ANALYTICS
=========================================================

Analyzes the TGSRN sector-rotation strategy against
simple benchmark strategies.

Main configuration:
    Top-3 sectors
    Rebalance every 5 trading days

Metrics:
    - Cumulative return
    - CAGR
    - Volatility
    - Sharpe ratio
    - Maximum drawdown
    - Calmar ratio
    - Win rate
    - Best period
    - Worst period
    - Average return
    - Downside deviation
    - Sortino ratio
    - Sector contribution
    - Yearly performance

=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

INITIAL_CAPITAL = 100000.0

TOP_K = 3

REBALANCE = 5

TRADING_DAYS = 252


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

OUTPUT_METRICS = (
    PROJECT_ROOT
    / "models"
    / "step34_performance_metrics.csv"
)

OUTPUT_EQUITY = (
    PROJECT_ROOT
    / "models"
    / "step34_equity_curve.csv"
)

OUTPUT_SECTOR = (
    PROJECT_ROOT
    / "models"
    / "step34_sector_contribution.csv"
)

OUTPUT_YEARLY = (
    PROJECT_ROOT
    / "models"
    / "step34_yearly_performance.csv"
)


# =========================================================
# LOAD DATA
# =========================================================

def load_test_data():

    print(
        "Loading model-ready sector data..."
    )

    data = pd.read_csv(
        DATA_FILE
    )

    data["Date"] = pd.to_datetime(
        data["Date"]
    )

    tgsrn = pd.read_csv(
        TGSRN_FILE
    )

    tgsrn["Date"] = pd.to_datetime(
        tgsrn["Date"]
    )

    print(
        f"Feature rows: {len(data)}"
    )

    print(
        f"TGSRN rows: {len(tgsrn)}"
    )

    # -----------------------------------------------------
    # Restrict features to actual test observations
    # -----------------------------------------------------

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
            "Test dataset alignment failed."
        )

    return test


# =========================================================
# BUILD MATRICES
# =========================================================

def build_matrices(
    test
):

    dates = sorted(
        test["Date"].unique()
    )

    sectors = sorted(
        test["sector"].unique()
    )

    prediction = (
        test
        .pivot(
            index="Date",
            columns="sector",
            values="prediction",
        )
        .reindex(
            index=dates,
            columns=sectors,
        )
    )

    actual = (
        test
        .pivot(
            index="Date",
            columns="sector",
            values="actual",
        )
        .reindex(
            index=dates,
            columns=sectors,
        )
    )

    if prediction.isna().any().any():

        raise ValueError(
            "Prediction matrix contains "
            "missing values."
        )

    if actual.isna().any().any():

        raise ValueError(
            "Actual matrix contains "
            "missing values."
        )

    return (
        dates,
        sectors,
        prediction.to_numpy(),
        actual.to_numpy(),
    )


# =========================================================
# RUN STRATEGY
# =========================================================

def run_strategy(
    dates,
    sectors,
    prediction,
    actual,
):

    capital = INITIAL_CAPITAL

    records = []

    sector_records = []

    for i in range(
        0,
        len(dates),
        REBALANCE,
    ):

        pred = prediction[i]

        realized = actual[i]

        ranking = np.argsort(
            pred
        )

        selected_indices = (
            ranking[-TOP_K:]
        )

        selected_sectors = [
            sectors[j]
            for j in selected_indices
        ]

        selected_returns = [
            realized[j]
            for j in selected_indices
        ]

        portfolio_return = (
            np.mean(
                selected_returns
            )
        )

        capital_before = capital

        capital *= (
            1
            + portfolio_return
        )

        records.append(
            {
                "Date": dates[i],
                "portfolio_return": (
                    portfolio_return
                ),
                "capital_before": (
                    capital_before
                ),
                "capital_after": (
                    capital
                ),
                "selected_sectors": (
                    " | ".join(
                        selected_sectors
                    )
                ),
            }
        )

        # -------------------------------------------------
        # Sector contribution
        # -------------------------------------------------

        equal_weight = (
            1.0 / TOP_K
        )

        for sector, ret in zip(
            selected_sectors,
            selected_returns,
        ):

            contribution = (
                equal_weight
                * ret
            )

            sector_records.append(
                {
                    "Date": dates[i],
                    "sector": sector,
                    "return": ret,
                    "weight": equal_weight,
                    "contribution": contribution,
                }
            )

    equity = pd.DataFrame(
        records
    )

    sector_contribution = pd.DataFrame(
        sector_records
    )

    if equity.empty:

        raise ValueError(
            "No backtest observations."
        )

    equity[
        "cumulative_return"
    ] = (
        equity["capital_after"]
        / INITIAL_CAPITAL
        - 1
    )

    equity[
        "running_max"
    ] = (
        equity["capital_after"]
        .cummax()
    )

    equity[
        "drawdown"
    ] = (
        equity["capital_after"]
        / equity["running_max"]
        - 1
    )

    return (
        equity,
        sector_contribution,
    )


# =========================================================
# PERFORMANCE METRICS
# =========================================================

def calculate_metrics(
    equity
):

    returns = equity[
        "portfolio_return"
    ]

    total_return = (
        equity[
            "capital_after"
        ].iloc[-1]
        / INITIAL_CAPITAL
        - 1
    )

    # -----------------------------------------------------
    # Time period
    # -----------------------------------------------------

    start_date = pd.to_datetime(
        equity["Date"].iloc[0]
    )

    end_date = pd.to_datetime(
        equity["Date"].iloc[-1]
    )

    days = (
        end_date
        - start_date
    ).days

    years = (
        days / 365.25
    )

    if years > 0:

        cagr = (
            (
                1
                + total_return
            )
            ** (1 / years)
            - 1
        )

    else:

        cagr = 0.0

    # -----------------------------------------------------
    # Volatility
    # -----------------------------------------------------

    period_volatility = (
        returns.std()
    )

    annualized_volatility = (
        period_volatility
        * np.sqrt(
            TRADING_DAYS
            / REBALANCE
        )
    )

    # -----------------------------------------------------
    # Sharpe
    # -----------------------------------------------------

    mean_return = (
        returns.mean()
    )

    if period_volatility > 0:

        sharpe = (
            mean_return
            / period_volatility
            * np.sqrt(
                TRADING_DAYS
                / REBALANCE
            )
        )

    else:

        sharpe = 0.0

    # -----------------------------------------------------
    # Downside deviation
    # -----------------------------------------------------

    negative_returns = (
        returns[
            returns < 0
        ]
    )

    if len(negative_returns) > 0:

        downside_deviation = (
            negative_returns.std()
            * np.sqrt(
                TRADING_DAYS
                / REBALANCE
            )
        )

        downside_mean = (
            negative_returns.mean()
        )

    else:

        downside_deviation = 0.0

        downside_mean = 0.0

    # -----------------------------------------------------
    # Sortino
    # -----------------------------------------------------

    if downside_deviation > 0:

        sortino = (
            mean_return
            / negative_returns.std()
            * np.sqrt(
                TRADING_DAYS
                / REBALANCE
            )
        )

    else:

        sortino = 0.0

    # -----------------------------------------------------
    # Maximum drawdown
    # -----------------------------------------------------

    max_drawdown = (
        equity[
            "drawdown"
        ].min()
    )

    # -----------------------------------------------------
    # Calmar
    # -----------------------------------------------------

    if max_drawdown < 0:

        calmar = (
            cagr
            / abs(max_drawdown)
        )

    else:

        calmar = 0.0

    # -----------------------------------------------------
    # Win rate
    # -----------------------------------------------------

    win_rate = (
        np.mean(
            returns > 0
        )
        * 100
    )

    # -----------------------------------------------------
    # Best / worst
    # -----------------------------------------------------

    best_period = (
        returns.max()
    )

    worst_period = (
        returns.min()
    )

    # -----------------------------------------------------
    # Average
    # -----------------------------------------------------

    average_period_return = (
        returns.mean()
    )

    median_period_return = (
        returns.median()
    )

    return {
        "Initial Capital": INITIAL_CAPITAL,
        "Final Capital": equity[
            "capital_after"
        ].iloc[-1],
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": (
            annualized_volatility
        ),
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Maximum Drawdown": max_drawdown,
        "Calmar Ratio": calmar,
        "Win Rate": win_rate,
        "Average Period Return": (
            average_period_return
        ),
        "Median Period Return": (
            median_period_return
        ),
        "Best Period": best_period,
        "Worst Period": worst_period,
        "Backtest Periods": len(
            equity
        ),
        "Start Date": start_date,
        "End Date": end_date,
    }


# =========================================================
# YEARLY PERFORMANCE
# =========================================================

def yearly_performance(
    equity
):

    df = equity.copy()

    df["Year"] = (
        pd.to_datetime(
            df["Date"]
        ).dt.year
    )

    records = []

    for year, group in df.groupby(
        "Year"
    ):

        yearly_return = (
            np.prod(
                1
                + group[
                    "portfolio_return"
                ]
            )
            - 1
        )

        positive_ratio = (
            np.mean(
                group[
                    "portfolio_return"
                ]
                > 0
            )
            * 100
        )

        records.append(
            {
                "Year": year,
                "Return": yearly_return,
                "Positive Period Ratio": (
                    positive_ratio
                ),
                "Periods": len(group),
            }
        )

    return pd.DataFrame(
        records
    )


# =========================================================
# SECTOR CONTRIBUTION
# =========================================================

def calculate_sector_contribution(
    sector_df
):

    result = (
        sector_df
        .groupby(
            "sector"
        )
        .agg(
            selections=(
                "sector",
                "count",
            ),
            average_return=(
                "return",
                "mean",
            ),
            total_contribution=(
                "contribution",
                "sum",
            ),
            average_contribution=(
                "contribution",
                "mean",
            ),
        )
        .reset_index()
    )

    result = result.sort_values(
        "total_contribution",
        ascending=False,
    )

    return result


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 34 — "
        "PERFORMANCE & RISK ANALYTICS"
    )
    print("=" * 90)

    print()
    print(
        f"Strategy: TGSRN"
    )

    print(
        f"Portfolio: Top-{TOP_K}"
    )

    print(
        f"Rebalance: Every "
        f"{REBALANCE} trading days"
    )

    print(
        f"Initial capital: "
        f"₹{INITIAL_CAPITAL:,.0f}"
    )

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    test = load_test_data()

    # -----------------------------------------------------
    # MATRICES
    # -----------------------------------------------------

    (
        dates,
        sectors,
        prediction,
        actual,
    ) = build_matrices(
        test
    )

    print()
    print(
        f"Test observations: "
        f"{len(dates)}"
    )

    print(
        f"Sectors: "
        f"{len(sectors)}"
    )

    print(
        f"Date range: "
        f"{dates[0]} → {dates[-1]}"
    )

    # -----------------------------------------------------
    # BACKTEST
    # -----------------------------------------------------

    print()
    print(
        "Running performance backtest..."
    )

    (
        equity,
        sector_contribution,
    ) = run_strategy(
        dates,
        sectors,
        prediction,
        actual,
    )

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    metrics = calculate_metrics(
        equity
    )

    # -----------------------------------------------------
    # PRINT METRICS
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "TGSRN PERFORMANCE METRICS"
    )
    print("=" * 90)

    print(
        f"Initial capital: "
        f"₹{metrics['Initial Capital']:,.2f}"
    )

    print(
        f"Final capital: "
        f"₹{metrics['Final Capital']:,.2f}"
    )

    print(
        f"Total return: "
        f"{metrics['Total Return'] * 100:.2f}%"
    )

    print(
        f"CAGR: "
        f"{metrics['CAGR'] * 100:.2f}%"
    )

    print(
        f"Annualized volatility: "
        f"{metrics['Annualized Volatility'] * 100:.2f}%"
    )

    print(
        f"Sharpe ratio: "
        f"{metrics['Sharpe Ratio']:.3f}"
    )

    print(
        f"Sortino ratio: "
        f"{metrics['Sortino Ratio']:.3f}"
    )

    print(
        f"Maximum drawdown: "
        f"{metrics['Maximum Drawdown'] * 100:.2f}%"
    )

    print(
        f"Calmar ratio: "
        f"{metrics['Calmar Ratio']:.3f}"
    )

    print(
        f"Win rate: "
        f"{metrics['Win Rate']:.2f}%"
    )

    print(
        f"Average period return: "
        f"{metrics['Average Period Return'] * 100:.4f}%"
    )

    print(
        f"Median period return: "
        f"{metrics['Median Period Return'] * 100:.4f}%"
    )

    print(
        f"Best period: "
        f"{metrics['Best Period'] * 100:.4f}%"
    )

    print(
        f"Worst period: "
        f"{metrics['Worst Period'] * 100:.4f}%"
    )

    print(
        f"Backtest periods: "
        f"{metrics['Backtest Periods']}"
    )

    # -----------------------------------------------------
    # EQUITY CURVE SAMPLE
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "EQUITY CURVE — LAST 10 OBSERVATIONS"
    )
    print("=" * 90)

    print(
        equity[
            [
                "Date",
                "portfolio_return",
                "capital_after",
                "cumulative_return",
                "drawdown",
                "selected_sectors",
            ]
        ]
        .tail(10)
        .to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # YEARLY
    # -----------------------------------------------------

    yearly = yearly_performance(
        equity
    )

    print()
    print("=" * 90)
    print(
        "YEARLY PERFORMANCE"
    )
    print("=" * 90)

    print(
        yearly.to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # SECTOR CONTRIBUTION
    # -----------------------------------------------------

    sector_summary = (
        calculate_sector_contribution(
            sector_contribution
        )
    )

    print()
    print("=" * 90)
    print(
        "SECTOR CONTRIBUTION"
    )
    print("=" * 90)

    print(
        sector_summary.to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------------

    metrics_df = pd.DataFrame(
        [
            metrics
        ]
    )

    metrics_df.to_csv(
        OUTPUT_METRICS,
        index=False,
    )

    equity.to_csv(
        OUTPUT_EQUITY,
        index=False,
    )

    sector_summary.to_csv(
        OUTPUT_SECTOR,
        index=False,
    )

    yearly.to_csv(
        OUTPUT_YEARLY,
        index=False,
    )

    # -----------------------------------------------------
    # FINAL STATUS
    # -----------------------------------------------------

    print()
    print("=" * 90)

    print(
        "Performance metrics saved to:"
    )

    print(
        OUTPUT_METRICS
    )

    print()

    print(
        "Equity curve saved to:"
    )

    print(
        OUTPUT_EQUITY
    )

    print()

    print(
        "Sector contribution saved to:"
    )

    print(
        OUTPUT_SECTOR
    )

    print()

    print(
        "Yearly performance saved to:"
    )

    print(
        OUTPUT_YEARLY
    )

    print("=" * 90)

    print(
        "STEP 34 STATUS: PASSED"
    )

    print("=" * 90)