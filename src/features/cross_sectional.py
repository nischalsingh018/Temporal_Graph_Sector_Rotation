"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Cross-Sectional Sector Ranking Engine

Transforms sector features into date-wise cross-sectional
scores and ranks for sector-rotation analysis.

Author: Nischal Singh
=========================================================
"""

import numpy as np
import pandas as pd


# =========================================================
# RANKING FEATURES
# =========================================================

RANKING_FEATURES = [
    "relative_strength",
    "relative_strength_5d",
    "relative_strength_20d",
    "relative_strength_60d",
    "momentum_5d",
    "momentum_20d",
    "momentum_60d",
    "momentum_120d",
]


# =========================================================
# CROSS-SECTIONAL Z-SCORE
# =========================================================

def cross_sectional_zscore(
    data: pd.DataFrame,
    column: str,
) -> pd.Series:
    """
    Calculate a date-wise cross-sectional z-score.

    Each sector is compared only with other sectors
    observed on the same date.
    """

    def zscore(group: pd.Series) -> pd.Series:

        mean = group.mean()
        std = group.std(ddof=0)

        if std == 0 or pd.isna(std):

            return pd.Series(
                0.0,
                index=group.index,
            )

        return (
            group - mean
        ) / std

    return (
        data.groupby(level="Date")[column]
        .transform(zscore)
    )


# =========================================================
# BUILD CROSS-SECTIONAL SCORES
# =========================================================

def build_cross_sectional_scores(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build date-wise standardized scores for all ranking
    features.
    """

    result = data.copy()

    for feature in RANKING_FEATURES:

        score_column = (
            f"{feature}_z"
        )

        result[score_column] = (
            cross_sectional_zscore(
                result,
                feature,
            )
        )

    return result


# =========================================================
# COMPOSITE SECTOR SCORE
# =========================================================

def calculate_composite_score(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate the composite sector-rotation score.

    The relative-strength signals receive the largest
    contribution because relative performance is the
    primary objective of the model.

    Momentum provides secondary confirmation.
    """

    result = data.copy()

    # -----------------------------------------------------
    # Relative-strength component
    # -----------------------------------------------------

    rs_columns = [
        "relative_strength_z",
        "relative_strength_5d_z",
        "relative_strength_20d_z",
        "relative_strength_60d_z",
    ]

    result["relative_strength_score"] = (
        result[rs_columns].mean(axis=1)
    )

    # -----------------------------------------------------
    # Momentum component
    # -----------------------------------------------------

    momentum_columns = [
        "momentum_5d_z",
        "momentum_20d_z",
        "momentum_60d_z",
        "momentum_120d_z",
    ]

    result["momentum_score"] = (
        result[momentum_columns].mean(axis=1)
    )

    # -----------------------------------------------------
    # Composite score
    # -----------------------------------------------------

    result["composite_sector_score"] = (
        0.70
        * result["relative_strength_score"]
        +
        0.30
        * result["momentum_score"]
    )

    return result


# =========================================================
# SECTOR RANK
# =========================================================

def calculate_sector_rank(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Rank sectors cross-sectionally on each date.

    Rank 1 = strongest sector.
    """

    result = data.copy()

    result["sector_rank"] = (
        result.groupby(level="Date")[
            "composite_sector_score"
        ]
        .rank(
            ascending=False,
            method="first",
        )
    )

    return result


# =========================================================
# COMPLETE RANKING PIPELINE
# =========================================================

def build_sector_rankings(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the complete cross-sectional sector-ranking
    dataset.
    """

    result = build_cross_sectional_scores(
        data
    )

    result = calculate_composite_score(
        result
    )

    result = calculate_sector_rank(
        result
    )

    return result
