"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Data Downloader Module

Downloads historical NSE sector index data using
Yahoo Finance and stores validated raw datasets locally.

Author: Nischal Singh
=========================================================
"""

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.settings import (
    RAW_DATA_DIR,
    START_DATE,
    END_DATE,
    SECTOR_INDICES,
    BENCHMARK,
    BENCHMARK_NAME,
)


# =========================================================
# LOGGER
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# DATA DOWNLOADER
# =========================================================

def download_sector_data(
    sector_name: str,
    ticker: str,
) -> pd.DataFrame | None:
    """
    Download historical data for a single NSE sector index.

    Parameters
    ----------
    sector_name : str
        Human-readable sector name.

    ticker : str
        Yahoo Finance ticker symbol.

    Returns
    -------
    pd.DataFrame | None
        Downloaded data if successful, otherwise None.
    """

    logger.info(
        "Downloading %s (%s)",
        sector_name,
        ticker,
    )

    try:
        data = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            logger.warning(
                "No data returned for %s (%s)",
                sector_name,
                ticker,
            )
            return None

        # -------------------------------------------------
        # Handle Yahoo Finance MultiIndex columns
        # -------------------------------------------------

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # -------------------------------------------------
        # Validate required columns
        # -------------------------------------------------

        required_columns = {
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        }

        missing_columns = required_columns - set(data.columns)

        if missing_columns:
            logger.error(
                "%s is missing columns: %s",
                sector_name,
                sorted(missing_columns),
            )
            return None

        # -------------------------------------------------
        # Remove rows with missing closing prices
        # -------------------------------------------------

        data = data.dropna(subset=["Close"])

        if data.empty:
            logger.warning(
                "%s contains no valid observations",
                sector_name,
            )
            return None

        # -------------------------------------------------
        # Standardize index
        # -------------------------------------------------

        data.index = pd.to_datetime(data.index)

        data = data.sort_index()

        # -------------------------------------------------
        # Save raw data
        # -------------------------------------------------

        RAW_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        safe_name = (
            sector_name
            .lower()
            .replace(" ", "_")
        )

        output_path = RAW_DATA_DIR / f"{safe_name}.csv"

        data.to_csv(output_path)

        logger.info(
            "Saved %s → %s | %d rows",
            sector_name,
            output_path,
            len(data),
        )

        return data

    except Exception as exc:
        logger.exception(
            "Failed to download %s (%s): %s",
            sector_name,
            ticker,
            exc,
        )

        return None
    # =========================================================
# DOWNLOAD BENCHMARK
# =========================================================

def download_benchmark() -> pd.DataFrame | None:
    """
    Download historical NIFTY 50 benchmark data.

    Returns
    -------
    pd.DataFrame | None
        Downloaded benchmark data if successful.
    """

    logger.info(
        "Downloading benchmark %s (%s)",
        BENCHMARK_NAME,
        BENCHMARK,
    )

    try:
        data = yf.download(
            BENCHMARK,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            logger.warning(
                "No data returned for benchmark %s",
                BENCHMARK,
            )
            return None

        # Handle Yahoo Finance MultiIndex columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required_columns = {
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        }

        missing_columns = (
            required_columns - set(data.columns)
        )

        if missing_columns:
            logger.error(
                "Benchmark missing columns: %s",
                sorted(missing_columns),
            )
            return None

        data = data.dropna(subset=["Close"])

        data.index = pd.to_datetime(data.index)

        data = data.sort_index()

        RAW_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = RAW_DATA_DIR / "nifty_50.csv"

        data.to_csv(output_path)

        logger.info(
            "Saved %s → %s | %d rows",
            BENCHMARK_NAME,
            output_path,
            len(data),
        )

        return data

    except Exception as exc:
        logger.exception(
            "Failed to download benchmark %s: %s",
            BENCHMARK_NAME,
            exc,
        )

        return None


# =========================================================
# DOWNLOAD ALL SECTORS
# =========================================================

def download_all_sectors() -> dict[str, pd.DataFrame]:
    """
    Download all configured NSE sector indices.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary containing successfully downloaded datasets.
    """

    results: dict[str, pd.DataFrame] = {}

    logger.info(
        "Starting sector data download for %d sectors.",
        len(SECTOR_INDICES),
    )

    for sector_name, ticker in SECTOR_INDICES.items():

        data = download_sector_data(
            sector_name=sector_name,
            ticker=ticker,
        )

        if data is not None:
            results[sector_name] = data

    logger.info(
        "Download completed: %d/%d sectors successful.",
        len(results),
        len(SECTOR_INDICES),
    )

    return results


# =========================================================
# SCRIPT ENTRY POINT
# =========================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    download_all_sectors()

    download_benchmark()