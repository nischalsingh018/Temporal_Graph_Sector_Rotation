"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Volatility & Risk Feature Engine

Calculates multi-horizon realized volatility and
downside volatility for sector indices.

Author: Nischal Singh
=========================================================
"""

import numpy as np
import pandas as pd


# =========================================================
# REALIZED VOLATILITY
# =========================================================

def calculate_volatility(
    close: pd.Series,
    windows: tuple[int, ...] = (5, 20, 60),
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """
    Calculate rolling annualized realized volatility.

    Parameters
    ----------
    close : pd.Series
        Closing-price series.

    windows : tuple[int, ...]
        Rolling volatility horizons in trading days.

    annualization_factor : int
        Trading-day annualization factor.

    Returns
    -------
    pd.DataFrame
        Multi-horizon annualized volatility features.
    """

    returns = close.pct_change()

    features = pd.DataFrame(
        index=close.index
    )

    for window in windows:

        column_name = f"volatility_{window}d"

        features[column_name] = (
            returns
            .rolling(window)
            .std()
            * np.sqrt(annualization_factor)
        )

    return features


# =========================================================
# DOWNSIDE VOLATILITY
# =========================================================

def calculate_downside_volatility(
    close: pd.Series,
    windows: tuple[int, ...] = (20, 60),
    annualization_factor: int = 252,
) -> pd.DataFrame:
    """
    Calculate annualized downside volatility.

    Only negative daily returns contribute to the
    downside-risk estimate.

    Parameters
    ----------
    close : pd.Series
        Closing-price series.

    windows : tuple[int, ...]
        Rolling downside-volatility horizons.

    annualization_factor : int
        Trading-day annualization factor.

    Returns
    -------
    pd.DataFrame
        Downside-volatility features.
    """

    returns = close.pct_change()

    negative_returns = returns.where(
        returns < 0,
        0.0,
    )

    features = pd.DataFrame(
        index=close.index
    )

    for window in windows:

        column_name = (
            f"downside_volatility_{window}d"
        )

        features[column_name] = (
            negative_returns
            .rolling(window)
            .std()
            * np.sqrt(annualization_factor)
        )

    return features


# =========================================================
# COMPLETE RISK FEATURE SET
# =========================================================

def build_volatility_features(
    close: pd.Series,
) -> pd.DataFrame:
    """
    Build the complete volatility and downside-risk
    feature set.
    """

    volatility = calculate_volatility(
        close=close,
    )

    downside = calculate_downside_volatility(
        close=close,
    )

    return pd.concat(
        [
            volatility,
            downside,
        ],
        axis=1,
    )