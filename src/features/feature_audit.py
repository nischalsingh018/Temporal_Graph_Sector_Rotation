"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Feature Quality Audit

Performs structural and numerical quality checks on the
master sector feature dataset before graph construction.

Author: Nischal Singh
=========================================================
"""

import numpy as np
import pandas as pd


# =========================================================
# REQUIRED IDENTIFIERS
# =========================================================

IDENTIFIER_COLUMNS = {
    "sector",
    "ticker",
}


# =========================================================
# AUDIT DATASET
# =========================================================

def audit_features(
    features: pd.DataFrame,
) -> dict:
    """
    Perform quality checks on the master feature dataset.

    Parameters
    ----------
    features : pd.DataFrame
        Combined sector feature dataset.

    Returns
    -------
    dict
        Audit results.
    """

    report = {}

    # -----------------------------------------------------
    # Basic dimensions
    # -----------------------------------------------------

    report["rows"] = len(features)

    report["columns"] = len(features.columns)

    # -----------------------------------------------------
    # Sector count
    # -----------------------------------------------------

    if "sector" in features.columns:

        report["sector_count"] = (
            features["sector"].nunique()
        )

    else:

        report["sector_count"] = 0

    # -----------------------------------------------------
    # Required identifiers
    # -----------------------------------------------------

    report["missing_identifier_columns"] = sorted(
        IDENTIFIER_COLUMNS
        - set(features.columns)
    )

    # -----------------------------------------------------
    # Missing values
    # -----------------------------------------------------

    report["total_missing_values"] = int(
        features.isna().sum().sum()
    )

    missing_by_column = (
        features.isna()
        .sum()
        .sort_values(ascending=False)
    )

    report["missing_by_column"] = (
        missing_by_column[
            missing_by_column > 0
        ]
        .to_dict()
    )

    # -----------------------------------------------------
    # Infinite values
    # -----------------------------------------------------

    numeric_features = features.select_dtypes(
        include=[np.number]
    )

    report["infinite_values"] = int(
        np.isinf(
            numeric_features.to_numpy()
        ).sum()
    )

    # -----------------------------------------------------
    # Duplicate date-sector observations
    # -----------------------------------------------------

    if "sector" in features.columns:

        duplicate_mask = (
            features.reset_index()
            .duplicated(
                subset=["Date", "sector"],
                keep=False,
            )
        )

        report["duplicate_date_sector_rows"] = int(
            duplicate_mask.sum()
        )

    else:

        report["duplicate_date_sector_rows"] = -1

    # -----------------------------------------------------
    # Date coverage
    # -----------------------------------------------------

    report["date_count"] = (
        features.index.nunique()
    )

    report["earliest_date"] = (
        features.index.min()
    )

    report["latest_date"] = (
        features.index.max()
    )

    # -----------------------------------------------------
    # Sector completeness
    # -----------------------------------------------------

    if "sector" in features.columns:

        sector_counts = (
            features.groupby("sector")
            .size()
            .sort_values()
        )

        report["sector_row_counts"] = (
            sector_counts.to_dict()
        )

    else:

        report["sector_row_counts"] = {}

    # -----------------------------------------------------
    # Cross-sectional completeness
    # -----------------------------------------------------

    if "sector" in features.columns:

        sector_counts_by_date = (
            features.groupby(features.index)["sector"]
            .nunique()
        )

        expected_sector_count = (
            features["sector"].nunique()
        )

        incomplete_dates = (
            sector_counts_by_date
            < expected_sector_count
        )

        report["incomplete_dates"] = int(
            incomplete_dates.sum()
        )

        report["minimum_sectors_per_date"] = int(
            sector_counts_by_date.min()
        )

        report["maximum_sectors_per_date"] = int(
            sector_counts_by_date.max()
        )

    else:

        report["incomplete_dates"] = -1

        report["minimum_sectors_per_date"] = -1

        report["maximum_sectors_per_date"] = -1

    # -----------------------------------------------------
    # Numeric feature columns
    # -----------------------------------------------------

    report["numeric_feature_count"] = (
        len(numeric_features.columns)
    )

    report["numeric_feature_columns"] = (
        numeric_features.columns.tolist()
    )

    # -----------------------------------------------------
    # Overall quality status
    # -----------------------------------------------------

    report["status"] = "PASS"

    if report["missing_identifier_columns"]:
        report["status"] = "FAIL"

    if report["infinite_values"] > 0:
        report["status"] = "FAIL"

    if report["duplicate_date_sector_rows"] > 0:
        report["status"] = "FAIL"

    if report["incomplete_dates"] > 0:
        report["status"] = "FAIL"

    return report


# =========================================================
# PRINT AUDIT REPORT
# =========================================================

def print_audit_report(
    report: dict,
) -> None:
    """
    Print a human-readable audit report.
    """

    print("\n")
    print("=" * 90)
    print("TGSRN FEATURE QUALITY AUDIT")
    print("=" * 90)

    print(
        f"Rows: {report['rows']}"
    )

    print(
        f"Columns: {report['columns']}"
    )

    print(
        f"Sectors: {report['sector_count']}"
    )

    print(
        f"Unique dates: {report['date_count']}"
    )

    print(
        f"Date range: "
        f"{report['earliest_date']} → "
        f"{report['latest_date']}"
    )

    print("-" * 90)

    print(
        f"Total missing values: "
        f"{report['total_missing_values']}"
    )

    print(
        f"Infinite values: "
        f"{report['infinite_values']}"
    )

    print(
        f"Duplicate date-sector rows: "
        f"{report['duplicate_date_sector_rows']}"
    )

    print(
        f"Incomplete dates: "
        f"{report['incomplete_dates']}"
    )

    print(
        f"Minimum sectors/date: "
        f"{report['minimum_sectors_per_date']}"
    )

    print(
        f"Maximum sectors/date: "
        f"{report['maximum_sectors_per_date']}"
    )

    print("-" * 90)

    print("Rows by sector:")

    for sector, count in (
        report["sector_row_counts"].items()
    ):

        print(
            f"  {sector}: {count}"
        )

    print("-" * 90)

    if report["missing_by_column"]:

        print("Missing values by column:")

        for column, count in (
            report["missing_by_column"].items()
        ):

            print(
                f"  {column}: {count}"
            )

    else:

        print(
            "Missing values by column: NONE"
        )

    print("-" * 90)

    print(
        f"NUMERIC FEATURES: "
        f"{report['numeric_feature_count']}"
    )

    print(
        f"AUDIT STATUS: "
        f"{report['status']}"
    )

    print("=" * 90)


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    from src.features.feature_pipeline import (
        build_all_sector_features,
    )

    print(
        "Building master feature dataset..."
    )

    features = (
        build_all_sector_features()
    )

    report = audit_features(
        features
    )

    print_audit_report(
        report
    )