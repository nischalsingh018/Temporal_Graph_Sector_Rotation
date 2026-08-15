"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Relative Strength Engine

Calculates sector performance relative to the NIFTY 50
benchmark across multiple rolling horizons.

Author: Nischal Singh
=========================================================
"""

import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


# =========================================================
# LOAD CLOSE PRICES
# =========================================================

def load_close_prices(
    file_path: Path,
) -> pd.Series:
    """
    Load closing prices from a raw CSV file.

    Parameters
    ----------
    file_path : Path
        Path to the sector or benchmark CSV.

    Returns
    -------
    pd.Series
        Clean closing-price series.
    """

    data = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True,
    )

    close = pd.to_numeric(
        data["Close"],
        errors="coerce",
    )

    close = close.dropna()

    close = close.sort_index()

    return close


# =========================================================
# CALCULATE RETURNS
# =========================================================

def calculate_returns(
    close: pd.Series,
) -> pd.Series:
    """
    Calculate daily percentage returns.

    Parameters
    ----------
    close : pd.Series
        Closing-price series.

    Returns
    -------
    pd.Series
        Daily returns.
    """

    return close.pct_change()


# =========================================================
# CALCULATE RELATIVE STRENGTH
# =========================================================

def calculate_relative_strength(
    sector_close: pd.Series,
    benchmark_close: pd.Series,
) -> pd.DataFrame:
    """
    Calculate sector relative strength versus NIFTY 50.

    Relative strength is defined as:

        sector return - benchmark return

    Parameters
    ----------
    sector_close : pd.Series
        Sector closing prices.

    benchmark_close : pd.Series
        NIFTY 50 closing prices.

    Returns
    -------
    pd.DataFrame
        Daily sector return, benchmark return,
        and relative-strength signal.
    """

    combined = pd.concat(
        [
            sector_close.rename("sector_close"),
            benchmark_close.rename("benchmark_close"),
        ],
        axis=1,
        join="inner",
    )

    combined = combined.dropna()

    combined["sector_return"] = (
        combined["sector_close"].pct_change()
    )

    combined["benchmark_return"] = (
        combined["benchmark_close"].pct_change()
    )

    combined["relative_strength"] = (
        combined["sector_return"]
        - combined["benchmark_return"]
    )

    return combined.dropna()


# =========================================================
# ROLLING RELATIVE STRENGTH
# =========================================================

def calculate_rolling_relative_strength(
    relative_strength: pd.Series,
    windows: tuple[int, ...] = (5, 20, 60),
) -> pd.DataFrame:
    """
    Calculate rolling relative-strength measures.

    Parameters
    ----------
    relative_strength : pd.Series
        Daily relative-strength series.

    windows : tuple[int, ...]
        Rolling horizons in trading days.

    Returns
    -------
    pd.DataFrame
        Rolling relative-strength features.
    """

    features = pd.DataFrame(
        index=relative_strength.index
    )

    for window in windows:

        column_name = (
            f"relative_strength_{window}d"
        )

        features[column_name] = (
            relative_strength
            .rolling(window)
            .sum()
        )

    return features


# =========================================================
# COMPLETE RELATIVE STRENGTH FEATURE SET
# =========================================================

def build_relative_strength_features(
    sector_close: pd.Series,
    benchmark_close: pd.Series,
) -> pd.DataFrame:
    """
    Build the complete relative-strength feature set.

    Returns
    -------
    pd.DataFrame
        Daily and rolling relative-strength features.
    """

    rs_data = calculate_relative_strength(
        sector_close=sector_close,
        benchmark_close=benchmark_close,
    )

    rolling_features = (
        calculate_rolling_relative_strength(
            relative_strength=rs_data[
                "relative_strength"
            ]
        )
    )

    result = pd.concat(
        [
            rs_data,
            rolling_features,
        ],
        axis=1,
    )

    logger.info(
        "Generated %d relative-strength observations.",
        len(result),
    )

    return result