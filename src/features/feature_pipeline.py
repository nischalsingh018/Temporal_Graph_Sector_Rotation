"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Master Feature Pipeline

Builds the complete sector-level feature matrix from
downloaded NSE sector indices and the NIFTY 50 benchmark.

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import pandas as pd

from config.settings import RAW_DATA_DIR, SECTOR_INDICES

from src.features.relative_strength import (
    load_close_prices,
    build_relative_strength_features,
)

from src.features.momentum import (
    calculate_momentum,
)

from src.features.volatility import (
    build_volatility_features,
)

from src.features.trend import (
    build_trend_features,
)


# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# =========================================================
# LOAD BENCHMARK
# =========================================================

def load_benchmark() -> pd.Series:
    """
    Load NIFTY 50 closing prices.
    """

    benchmark_file = (
        RAW_DATA_DIR / "nifty_50.csv"
    )

    return load_close_prices(
        benchmark_file
    )


# =========================================================
# BUILD FEATURES FOR ONE SECTOR
# =========================================================

def build_sector_features(
    sector_name: str,
    ticker: str,
    benchmark_close: pd.Series,
) -> pd.DataFrame:
    """
    Build the complete feature set for one sector.

    Parameters
    ----------
    sector_name : str
        Human-readable sector name.

    ticker : str
        Yahoo Finance ticker.

    benchmark_close : pd.Series
        NIFTY 50 closing prices.

    Returns
    -------
    pd.DataFrame
        Sector feature matrix.
    """

    safe_name = (
        sector_name
        .lower()
        .replace(" ", "_")
    )

    sector_file = (
        RAW_DATA_DIR / f"{safe_name}.csv"
    )

    sector_close = load_close_prices(
        sector_file
    )

    # -----------------------------------------------------
    # Relative Strength
    # -----------------------------------------------------

    relative_strength = (
        build_relative_strength_features(
            sector_close=sector_close,
            benchmark_close=benchmark_close,
        )
    )

    # -----------------------------------------------------
    # Momentum
    # -----------------------------------------------------

    momentum = calculate_momentum(
        sector_close
    )

    # -----------------------------------------------------
    # Volatility
    # -----------------------------------------------------

    volatility = build_volatility_features(
        sector_close
    )

    # -----------------------------------------------------
    # Trend
    # -----------------------------------------------------

    trend = build_trend_features(
        sector_close
    )

    # -----------------------------------------------------
    # Combine
    # -----------------------------------------------------

    features = pd.concat(
    [
        relative_strength,
        momentum,
        volatility,
        trend,
    ],
    axis=1,
    sort=False,
)

    # -----------------------------------------------------
    # Add sector identifier
    # -----------------------------------------------------

    features["sector"] = sector_name

    features["ticker"] = ticker

    return features


# =========================================================
# BUILD ALL SECTOR FEATURES
# =========================================================

def build_all_sector_features() -> pd.DataFrame:
    """
    Build a combined temporal feature dataset for all
    configured sectors.

    Returns
    -------
    pd.DataFrame
        Multi-sector feature dataset.
    """

    benchmark_close = load_benchmark()

    all_features = []

    for sector_name, ticker in SECTOR_INDICES.items():

        print(
            f"Building features for {sector_name}..."
        )

        sector_features = build_sector_features(
            sector_name=sector_name,
            ticker=ticker,
            benchmark_close=benchmark_close,
        )

        all_features.append(
            sector_features
        )

    combined = pd.concat(
        all_features,
        axis=0,
    )

    combined = combined.sort_index()

    return combined


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    features = build_all_sector_features()

    print("\n")
    print("=" * 90)
    print("TEMPORAL GRAPH SECTOR FEATURE DATASET")
    print("=" * 90)

    print(
        f"Rows: {len(features)}"
    )

    print(
        f"Columns: {len(features.columns)}"
    )

    print(
        f"Sectors: "
        f"{features['sector'].nunique()}"
    )

    print(
        f"Date range: "
        f"{features.index.min()} → "
        f"{features.index.max()}"
    )

    print("=" * 90)

    print(
        "\nFeature columns:"
    )

    for column in features.columns:

        print(
            f"  • {column}"
        )

    print("=" * 90)

    print(
        "\nLatest observations:"
    )

    print(
        features.tail(9).to_string()
    )

    print("=" * 90)