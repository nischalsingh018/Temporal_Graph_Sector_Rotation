"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Model-Ready Feature Cleaner

Transforms the audited feature panel into a clean,
complete cross-sectional dataset suitable for temporal
graph construction.

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.feature_pipeline import (
    build_all_sector_features,
)


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

OUTPUT_FILE = (
    PROCESSED_DATA_DIR
    / "sector_features_clean.csv"
)


# =========================================================
# MODEL FEATURES
# =========================================================

MODEL_FEATURES = [
    # Relative strength
    "relative_strength",
    "relative_strength_5d",
    "relative_strength_20d",
    "relative_strength_60d",

    # Momentum
    "momentum_5d",
    "momentum_20d",
    "momentum_60d",
    "momentum_120d",

    # Volatility
    "volatility_5d",
    "volatility_20d",
    "volatility_60d",
    "downside_volatility_20d",
    "downside_volatility_60d",

    # Trend
    "price_vs_ma20",
    "price_vs_ma50",
    "price_vs_ma200",
    "ma20_vs_ma50",
    "ma50_vs_ma200",
    "trend_slope_20d",
]


# =========================================================
# CLEAN FEATURE DATASET
# =========================================================

def clean_features(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the model-ready sector feature panel.

    Cleaning rules:

    1. Keep only required model features.
    2. Require all nine sectors on each date.
    3. Remove rows with missing model features.
    4. Remove infinite numeric values.
    5. Preserve sector and ticker identifiers.
    """

    data = features.copy()

    # -----------------------------------------------------
    # Ensure date index
    # -----------------------------------------------------

    data.index = pd.to_datetime(
        data.index
    )

    data.index.name = "Date"

    # -----------------------------------------------------
    # Verify required columns
    # -----------------------------------------------------

    required_columns = (
    MODEL_FEATURES
    + [
        "sector_close",
        "sector",
        "ticker",
    ]
)

    missing_columns = (
        set(required_columns)
        - set(data.columns)
    )

    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # -----------------------------------------------------
    # Select required columns
    # -----------------------------------------------------

    data = data[
        required_columns
    ].copy()

    # -----------------------------------------------------
    # Remove infinite values
    # -----------------------------------------------------

    numeric_columns = (
        data.select_dtypes(
            include=[np.number]
        ).columns
    )

    data[numeric_columns] = (
        data[numeric_columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    # -----------------------------------------------------
    # Remove incomplete feature rows
    # -----------------------------------------------------

    data = data.dropna(
    subset=MODEL_FEATURES + ["sector_close"]
)
    # -----------------------------------------------------
    # Require all sectors on each date
    # -----------------------------------------------------

    sector_count = (
        data.groupby(data.index)["sector"]
        .nunique()
    )

    expected_sector_count = (
        data["sector"].nunique()
    )

    valid_dates = (
        sector_count[
            sector_count
            == expected_sector_count
        ]
        .index
    )

    data = data.loc[
        data.index.isin(valid_dates)
    ].copy()

    # -----------------------------------------------------
    # Remove duplicate date-sector records
    # -----------------------------------------------------

    data = (
        data.reset_index()
        .drop_duplicates(
            subset=["Date", "sector"],
            keep="last",
        )
        .set_index("Date")
    )

    # -----------------------------------------------------
    # Sort chronologically
    # -----------------------------------------------------

    data = data.sort_index()

    return data


# =========================================================
# SAVE DATASET
# =========================================================

def save_clean_features(
    data: pd.DataFrame,
) -> None:
    """
    Save the model-ready feature dataset.
    """

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        OUTPUT_FILE
    )

    print(
        f"\nSaved model-ready dataset → "
        f"{OUTPUT_FILE}"
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print(
        "Building master feature dataset..."
    )

    features = (
        build_all_sector_features()
    )

    print(
        f"Raw feature rows: "
        f"{len(features)}"
    )

    print(
        f"Raw feature columns: "
        f"{len(features.columns)}"
    )

    print(
        "\nCleaning model features..."
    )

    clean_data = clean_features(
        features
    )

    print("\n")
    print("=" * 90)
    print("MODEL-READY FEATURE DATASET")
    print("=" * 90)

    print(
        f"Rows: {len(clean_data)}"
    )

    print(
        f"Columns: {len(clean_data.columns)}"
    )

    print(
        f"Sectors: "
        f"{clean_data['sector'].nunique()}"
    )

    print(
        f"Dates: "
        f"{clean_data.index.nunique()}"
    )

    print(
        f"Date range: "
        f"{clean_data.index.min()} → "
        f"{clean_data.index.max()}"
    )

    print("=" * 90)

    print(
        "\nMissing values:"
    )

    print(
        clean_data[
            MODEL_FEATURES
        ]
        .isna()
        .sum()
        .to_string()
    )

    print("=" * 90)

    print(
        "\nSector observations:"
    )

    print(
        clean_data["sector"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("=" * 90)

    save_clean_features(
        clean_data
    )