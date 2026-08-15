"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Raw Data Validation Module

Validates downloaded sector datasets before they enter
the feature-engineering and graph-learning pipeline.

Author: Nischal Singh
=========================================================
"""

import logging
from pathlib import Path

import pandas as pd

from config.settings import RAW_DATA_DIR, SECTOR_INDICES


# =========================================================
# LOGGER
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# REQUIRED MARKET COLUMNS
# =========================================================

REQUIRED_COLUMNS = {
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
}


# =========================================================
# VALIDATE SINGLE DATASET
# =========================================================

def validate_dataset(
    sector_name: str,
    file_path: Path,
) -> dict:
    """
    Validate one downloaded sector dataset.

    Parameters
    ----------
    sector_name : str
        Human-readable sector name.

    file_path : Path
        Location of the CSV dataset.

    Returns
    -------
    dict
        Validation results for the dataset.
    """

    logger.info(
        "Validating %s",
        sector_name,
    )

    result = {
        "sector": sector_name,
        "file_exists": False,
        "rows": 0,
        "columns_valid": False,
        "duplicate_dates": 0,
        "missing_close": 0,
        "date_valid": False,
        "status": "FAILED",
    }

    # -----------------------------------------------------
    # Check file existence
    # -----------------------------------------------------

    if not file_path.exists():

        logger.error(
            "File not found: %s",
            file_path,
        )

        return result

    result["file_exists"] = True

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    try:

        data = pd.read_csv(
            file_path,
            index_col=0,
            parse_dates=True,
        )

    except Exception as exc:

        logger.exception(
            "Unable to read %s: %s",
            file_path,
            exc,
        )

        return result

    # -----------------------------------------------------
    # Row count
    # -----------------------------------------------------

    result["rows"] = len(data)

    # -----------------------------------------------------
    # Validate columns
    # -----------------------------------------------------

    available_columns = set(data.columns)

    missing_columns = (
        REQUIRED_COLUMNS - available_columns
    )

    if not missing_columns:

        result["columns_valid"] = True

    else:

        logger.warning(
            "%s missing columns: %s",
            sector_name,
            sorted(missing_columns),
        )

    # -----------------------------------------------------
    # Validate dates
    # -----------------------------------------------------

    date_index = pd.to_datetime(
        data.index,
        errors="coerce",
    )

    invalid_dates = date_index.isna().sum()

    if invalid_dates == 0:

        result["date_valid"] = True

    else:

        logger.warning(
            "%s contains %d invalid dates",
            sector_name,
            invalid_dates,
        )

    # -----------------------------------------------------
    # Duplicate dates
    # -----------------------------------------------------

    result["duplicate_dates"] = int(
        data.index.duplicated().sum()
    )

    # -----------------------------------------------------
    # Missing closing prices
    # -----------------------------------------------------

    if "Close" in data.columns:

        result["missing_close"] = int(
            data["Close"].isna().sum()
        )

    # -----------------------------------------------------
    # Final validation decision
    # -----------------------------------------------------

    if (
        result["file_exists"]
        and result["rows"] > 0
        and result["columns_valid"]
        and result["date_valid"]
        and result["duplicate_dates"] == 0
        and result["missing_close"] == 0
    ):

        result["status"] = "VALID"

    logger.info(
        "%s → %s",
        sector_name,
        result["status"],
    )

    return result


# =========================================================
# VALIDATE ALL DATASETS
# =========================================================

def validate_all_datasets() -> pd.DataFrame:
    """
    Validate every configured sector dataset.

    Returns
    -------
    pd.DataFrame
        Summary validation table.
    """

    results = []

    for sector_name in SECTOR_INDICES:

        safe_name = (
            sector_name
            .lower()
            .replace(" ", "_")
        )

        file_path = (
            RAW_DATA_DIR / f"{safe_name}.csv"
        )

        result = validate_dataset(
            sector_name=sector_name,
            file_path=file_path,
        )

        results.append(result)

    return pd.DataFrame(results)


# =========================================================
# SCRIPT ENTRY POINT
# =========================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    validation_report = validate_all_datasets()

    print("\n")
    print("=" * 80)
    print("RAW DATA VALIDATION REPORT")
    print("=" * 80)

    print(
        validation_report.to_string(
            index=False
        )
    )

    print("=" * 80)

    valid_count = (
        validation_report["status"]
        .eq("VALID")
        .sum()
    )

    total_count = len(
        validation_report
    )

    print(
        f"VALID DATASETS: "
        f"{valid_count}/{total_count}"
    )

    print("=" * 80)