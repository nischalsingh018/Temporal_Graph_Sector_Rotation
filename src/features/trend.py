"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Trend Feature Engine

Calculates moving-average and trend-structure features
for NSE sector indices.

Author: Nischal Singh
=========================================================
"""

import numpy as np
import pandas as pd


# =========================================================
# MOVING AVERAGES
# =========================================================

def calculate_moving_averages(
    close: pd.Series,
) -> pd.DataFrame:
    """
    Calculate 20, 50 and 200-day moving averages.
    """

    features = pd.DataFrame(
        index=close.index
    )

    features["ma_20"] = close.rolling(20).mean()
    features["ma_50"] = close.rolling(50).mean()
    features["ma_200"] = close.rolling(200).mean()

    return features


# =========================================================
# PRICE VS MOVING AVERAGE
# =========================================================

def calculate_ma_position(
    close: pd.Series,
    moving_averages: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate percentage distance between price and
    selected moving averages.
    """

    features = pd.DataFrame(
        index=close.index
    )

    features["price_vs_ma20"] = (
        close / moving_averages["ma_20"] - 1
    )

    features["price_vs_ma50"] = (
        close / moving_averages["ma_50"] - 1
    )

    features["price_vs_ma200"] = (
        close / moving_averages["ma_200"] - 1
    )

    return features


# =========================================================
# MOVING-AVERAGE STRUCTURE
# =========================================================

def calculate_ma_structure(
    moving_averages: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate relationships between moving averages.
    """

    features = pd.DataFrame(
        index=moving_averages.index
    )

    features["ma20_vs_ma50"] = (
        moving_averages["ma_20"]
        / moving_averages["ma_50"]
        - 1
    )

    features["ma50_vs_ma200"] = (
        moving_averages["ma_50"]
        / moving_averages["ma_200"]
        - 1
    )

    return features


# =========================================================
# TREND SLOPE
# =========================================================

def calculate_trend_slope(
    close: pd.Series,
    window: int = 20,
) -> pd.Series:
    """
    Estimate the normalized linear trend slope over a
    rolling window.

    The slope is normalized by the mean price so that
    sectors with different index levels remain comparable.
    """

    def rolling_slope(values: np.ndarray) -> float:

        x = np.arange(len(values))

        slope = np.polyfit(
            x,
            values,
            1,
        )[0]

        mean_price = np.mean(values)

        if mean_price == 0:
            return 0.0

        return slope / mean_price

    return close.rolling(window).apply(
        rolling_slope,
        raw=True,
    ).rename(
        f"trend_slope_{window}d"
    )


# =========================================================
# COMPLETE TREND FEATURE SET
# =========================================================

def build_trend_features(
    close: pd.Series,
) -> pd.DataFrame:
    """
    Build the complete trend feature set.
    """

    moving_averages = calculate_moving_averages(
        close
    )

    ma_position = calculate_ma_position(
        close,
        moving_averages,
    )

    ma_structure = calculate_ma_structure(
        moving_averages,
    )

    slope = calculate_trend_slope(
        close,
        window=20,
    )

    return pd.concat(
        [
            moving_averages,
            ma_position,
            ma_structure,
            slope,
        ],
        axis=1,
    )