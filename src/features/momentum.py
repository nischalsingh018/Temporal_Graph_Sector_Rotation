"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Momentum Feature Engine

Calculates multi-horizon price momentum for sector indices.

Author: Nischal Singh
=========================================================
"""

import pandas as pd


# =========================================================
# CALCULATE MOMENTUM
# =========================================================

def calculate_momentum(
    close: pd.Series,
    windows: tuple[int, ...] = (5, 20, 60, 120),
) -> pd.DataFrame:
    """
    Calculate multi-horizon price momentum.

    Momentum is measured as the percentage change in
    closing price over each specified trading horizon.

    Parameters
    ----------
    close : pd.Series
        Sector closing-price series.

    windows : tuple[int, ...]
        Momentum horizons in trading days.

    Returns
    -------
    pd.DataFrame
        Multi-horizon momentum features.
    """

    features = pd.DataFrame(
        index=close.index
    )

    for window in windows:

        column_name = f"momentum_{window}d"

        features[column_name] = (
            close.pct_change(window)
        )

    return features


# =========================================================
# NORMALIZED MOMENTUM
# =========================================================

def calculate_normalized_momentum(
    momentum: pd.DataFrame,
) -> pd.DataFrame:
    """
    Normalize momentum features using cross-sectional
    z-scores across the available observations.

    Parameters
    ----------
    momentum : pd.DataFrame
        Raw momentum features.

    Returns
    -------
    pd.DataFrame
        Normalized momentum features.
    """

    normalized = pd.DataFrame(
        index=momentum.index
    )

    for column in momentum.columns:

        mean = momentum[column].mean()

        std = momentum[column].std()

        if std == 0 or pd.isna(std):

            normalized[column] = 0.0

        else:

            normalized[column] = (
                momentum[column] - mean
            ) / std

    return normalized