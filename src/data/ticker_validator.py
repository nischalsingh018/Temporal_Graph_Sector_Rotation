"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Ticker Validation Module

Performs a lightweight pre-flight check on configured
Yahoo Finance ticker symbols before the main data pipeline
downloads the complete historical dataset.

Author: Nischal Singh
=========================================================
"""

import logging

import yfinance as yf

from config.settings import SECTOR_INDICES


# =========================================================
# LOGGER
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# VALIDATE SINGLE TICKER
# =========================================================

def validate_ticker(
    sector_name: str,
    ticker: str,
) -> bool:
    """
    Check whether a Yahoo Finance ticker returns market data.

    Parameters
    ----------
    sector_name : str
        Human-readable sector name.

    ticker : str
        Yahoo Finance ticker symbol.

    Returns
    -------
    bool
        True when usable data is returned, otherwise False.
    """

    logger.info(
        "Checking %s (%s)",
        sector_name,
        ticker,
    )

    try:
        data = yf.download(
            ticker,
            period="5d",
            auto_adjust=False,
            progress=False,
        )

        if data.empty:
            logger.warning(
                "FAILED | %s | No data returned",
                sector_name,
            )
            return False

        logger.info(
            "VALID | %s | %s",
            sector_name,
            ticker,
        )

        return True

    except Exception as exc:
        logger.error(
            "FAILED | %s | %s",
            sector_name,
            exc,
        )

        return False


# =========================================================
# VALIDATE ALL CONFIGURED TICKERS
# =========================================================

def validate_all_tickers() -> dict[str, bool]:
    """
    Validate every configured sector ticker.

    Returns
    -------
    dict[str, bool]
        Mapping of sector names to validation results.
    """

    results: dict[str, bool] = {}

    for sector_name, ticker in SECTOR_INDICES.items():

        results[sector_name] = validate_ticker(
            sector_name=sector_name,
            ticker=ticker,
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

    results = validate_all_tickers()

    print("\n" + "=" * 60)
    print("NSE SECTOR TICKER VALIDATION")
    print("=" * 60)

    for sector, valid in results.items():

        status = "VALID" if valid else "FAILED"

        print(
            f"{sector:<30} | {status}"
        )

    valid_count = sum(results.values())
    total_count = len(results)

    print("=" * 60)
    print(
        f"Result: {valid_count}/{total_count} tickers valid"
    )
    print("=" * 60)