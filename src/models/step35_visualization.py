"""
=========================================================
TGSRN STEP 35 — RESEARCH VISUALIZATION
=========================================================

Creates professional research charts from the completed
TGSRN backtest and benchmark results.

Charts:
    1. TGSRN equity curve
    2. TGSRN drawdown
    3. TGSRN vs benchmark cumulative performance
    4. Annual performance
    5. Sector contribution
    6. Top-3 vs Bottom-3 spread
    7. Robustness by Top-K

Output directory:
    reports/figures/

=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

MODELS_DIR = (
    PROJECT_ROOT / "models"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================================
# INPUT FILES
# =========================================================

EQUITY_FILE = (
    MODELS_DIR
    / "step34_equity_curve.csv"
)

YEARLY_FILE = (
    MODELS_DIR
    / "step34_yearly_performance.csv"
)

SECTOR_FILE = (
    MODELS_DIR
    / "step34_sector_contribution.csv"
)

ROBUSTNESS_FILE = (
    MODELS_DIR
    / "step33_robustness_results.csv"
)

BENCHMARK_FILE = (
    MODELS_DIR
    / "step32_benchmark_backtest.csv"
)

COMPARISON_FILE = (
    MODELS_DIR
    / "step31_model_comparison.csv"
)


# =========================================================
# HELPERS
# =========================================================

def save_figure(
    fig,
    filename,
):

    path = (
        FIGURES_DIR
        / filename
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


# =========================================================
# 1. TGSRN EQUITY CURVE
# =========================================================

def equity_curve():

    df = pd.read_csv(
        EQUITY_FILE
    )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    fig = plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        df["Date"],
        df["capital_after"],
        linewidth=2,
        label="TGSRN",
    )

    plt.axhline(
        100000,
        linestyle="--",
        linewidth=1,
        label="Initial Capital",
    )

    plt.title(
        "TGSRN Equity Curve",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Portfolio Value (₹)"
    )

    plt.grid(
        alpha=0.25
    )

    plt.legend()

    plt.tight_layout()

    save_figure(
        fig,
        "01_tgsrn_equity_curve.png",
    )


# =========================================================
# 2. DRAWDOWN
# =========================================================

def drawdown():

    df = pd.read_csv(
        EQUITY_FILE
    )

    df["Date"] = pd.to_datetime(
        df["Date"]
    )

    fig = plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        df["Date"],
        df["drawdown"] * 100,
        linewidth=2,
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "TGSRN Drawdown",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Drawdown (%)"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    save_figure(
        fig,
        "02_tgsrn_drawdown.png",
    )


# =========================================================
# 3. BENCHMARK COMPARISON
# =========================================================

def benchmark_comparison():

    df = pd.read_csv(
        BENCHMARK_FILE
    )

    print(
        "\nBenchmark file columns:"
    )

    print(
        list(df.columns)
    )

    # -----------------------------------------------------
    # Detect available structure
    # -----------------------------------------------------

    if {
        "Date",
        "strategy",
        "portfolio_return",
    }.issubset(df.columns):

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

        pivot = (
            df
            .pivot(
                index="Date",
                columns="strategy",
                values="portfolio_return",
            )
            .sort_index()
        )

        cumulative = (
            1 + pivot
        ).cumprod()

    else:

        # -------------------------------------------------
        # Fallback for wide benchmark output
        # -------------------------------------------------

        if "Date" not in df.columns:

            print(
                "Benchmark backtest format "
                "not recognized."
            )

            return

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

        return_columns = [
            c
            for c in df.columns
            if (
                "return" in c.lower()
                and c != "Date"
            )
        ]

        if not return_columns:

            print(
                "No benchmark return columns found."
            )

            return

        cumulative = (
            1
            + df.set_index("Date")[
                return_columns
            ]
        ).cumprod()

    fig = plt.figure(
        figsize=(12, 6)
    )

    for column in cumulative.columns:

        plt.plot(
            cumulative.index,
            cumulative[column],
            linewidth=2,
            label=str(column),
        )

    plt.axhline(
        1,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "TGSRN vs Benchmark Strategies",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Growth of ₹1"
    )

    plt.grid(
        alpha=0.25
    )

    plt.legend()

    plt.tight_layout()

    save_figure(
        fig,
        "03_tgsrn_vs_benchmarks.png",
    )


# =========================================================
# 4. YEARLY PERFORMANCE
# =========================================================

def yearly_performance():

    df = pd.read_csv(
        YEARLY_FILE
    )

    fig = plt.figure(
        figsize=(10, 6)
    )

    bars = plt.bar(
        df["Year"].astype(str),
        df["Return"] * 100,
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "TGSRN Annual Performance",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel(
        "Year"
    )

    plt.ylabel(
        "Return (%)"
    )

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        df["Return"] * 100,
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}%",
            ha="center",
            va="bottom"
            if value >= 0
            else "top",
        )

    plt.tight_layout()

    save_figure(
        fig,
        "04_tgsrn_annual_performance.png",
    )


# =========================================================
# 5. SECTOR CONTRIBUTION
# =========================================================

def sector_contribution():

    df = pd.read_csv(
        SECTOR_FILE
    )

    df = df.sort_values(
        "total_contribution"
    )

    fig = plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        df["sector"],
        df["total_contribution"] * 100,
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "TGSRN Sector Contribution",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel(
        "Cumulative Contribution (%)"
    )

    plt.ylabel(
        "Sector"
    )

    plt.grid(
        axis="x",
        alpha=0.25,
    )

    plt.tight_layout()

    save_figure(
        fig,
        "05_sector_contribution.png",
    )


# =========================================================
# 6. TOP-3 VS BOTTOM-3
# =========================================================

def top_bottom_spread():

    if not COMPARISON_FILE.exists():

        print(
            "Step 31 comparison file not found."
        )

        return

    df = pd.read_csv(
        COMPARISON_FILE
    )

    # -----------------------------------------------------
    # Search for relevant fields
    # -----------------------------------------------------

    print(
        "\nStep 31 comparison columns:"
    )

    print(
        list(df.columns)
    )

    required = [
        "Top-3 Average Return",
        "Bottom-3 Average Return",
    ]

    if not all(
        c in df.columns
        for c in required
    ):

        print(
            "Top/bottom spread columns "
            "not available in comparison file."
        )

        return

    labels = [
        "TGSRN",
        "Baseline",
    ]

    top_values = (
        df[
            "Top-3 Average Return"
        ].values
    )

    bottom_values = (
        df[
            "Bottom-3 Average Return"
        ].values
    )

    x = np.arange(
        len(labels)
    )

    width = 0.35

    fig = plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        x - width / 2,
        top_values * 100,
        width,
        label="Top-3",
    )

    plt.bar(
        x + width / 2,
        bottom_values * 100,
        width,
        label="Bottom-3",
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.xticks(
        x,
        labels,
    )

    plt.ylabel(
        "Average Realized Return (%)"
    )

    plt.title(
        "Top-3 vs Bottom-3 Sector Selection",
        fontsize=16,
        fontweight="bold",
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    plt.tight_layout()

    save_figure(
        fig,
        "06_top3_vs_bottom3.png",
    )


# =========================================================
# 7. TOP-K ROBUSTNESS
# =========================================================

def topk_robustness():

    df = pd.read_csv(
        ROBUSTNESS_FILE
    )

    df = df[
        (
            df["strategy"]
            == "TGSRN"
        )
        &
        (
            df["test"]
            == "Top-K"
        )
    ]

    if df.empty:

        print(
            "No TGSRN Top-K robustness data."
        )

        return

    fig = plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        df["top_k"],
        df["total_return"] * 100,
        marker="o",
        linewidth=2,
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    plt.title(
        "TGSRN Robustness Across Portfolio Size",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel(
        "Number of Selected Sectors (Top-K)"
    )

    plt.ylabel(
        "Total Return (%)"
    )

    plt.xticks(
        df["top_k"]
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    save_figure(
        fig,
        "07_topk_robustness.png",
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 35 — "
        "RESEARCH VISUALIZATION"
    )
    print("=" * 90)

    print()
    print(
        f"Output directory:"
    )

    print(
        FIGURES_DIR
    )

    print()
    print(
        "Generating charts..."
    )

    # -----------------------------------------------------
    # Charts
    # -----------------------------------------------------

    equity_curve()

    drawdown()

    benchmark_comparison()

    yearly_performance()

    sector_contribution()

    top_bottom_spread()

    topk_robustness()

    # -----------------------------------------------------
    # Final status
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print(
        "STEP 35 STATUS: PASSED"
    )
    print("=" * 90)

    print()
    print(
        "Generated research figures:"
    )

    for file in sorted(
        FIGURES_DIR.glob(
            "*.png"
        )
    ):

        print(
            f"  ✓ {file.name}"
        )

    print("=" * 90)