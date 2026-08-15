"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Configuration File

This file stores all global project settings.

Every module in the project imports values from here.

Author : Nischal Singh
=========================================================
"""

from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

# Root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"


# =========================================================
# DOWNLOAD SETTINGS
# =========================================================

START_DATE = "2015-01-01"

END_DATE = None


# =========================================================
# BENCHMARK
# =========================================================

BENCHMARK = "^NSEI"

BENCHMARK_NAME = "NIFTY 50"
# =========================================================
# NSE SECTOR INDICES
# =========================================================

SECTOR_INDICES = {
    "NIFTY AUTO": "^CNXAUTO",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY IT": "^CNXIT",
    "NIFTY MEDIA": "^CNXMEDIA",
    "NIFTY METAL": "^CNXMETAL",
    "NIFTY PHARMA": "^CNXPHARMA",
    "NIFTY PSU BANK": "^CNXPSUBANK",
    "NIFTY REALTY": "^CNXREALTY",
}