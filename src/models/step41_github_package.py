"""
=========================================================
TGSRN STEP 41 — GITHUB PACKAGE & REPOSITORY VALIDATION
=========================================================

Creates a professional GitHub-ready README, .gitignore,
requirements.txt and validates the actual project directory.

=========================================================
"""

from pathlib import Path
import sys


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SRC_DIR = PROJECT_ROOT / "src"


# =========================================================
# HEADER
# =========================================================

print()
print("=" * 90)
print("TGSRN STEP 41 — GITHUB PACKAGE & REPOSITORY VALIDATION")
print("=" * 90)

print()
print(f"Project root:")
print(PROJECT_ROOT)


# =========================================================
# REQUIRED DIRECTORIES
# =========================================================

required_directories = {

    "src": SRC_DIR,

    "models": MODELS_DIR,

    "reports": REPORTS_DIR,

    "figures": FIGURES_DIR,

}


print()
print("=" * 90)
print("DIRECTORY VALIDATION")
print("=" * 90)

directory_failures = []

for name, path in required_directories.items():

    if path.exists() and path.is_dir():

        print(
            f"✓ {name}: {path}"
        )

    else:

        print(
            f"✗ {name}: MISSING"
        )

        directory_failures.append(name)


# =========================================================
# REQUIRED ARTIFACTS
# =========================================================

required_files = [

    # Models
    "models/tgsrn_best.pt",
    "models/tgsrn_improved_best.pt",

    # Training
    "models/training_history.csv",
    "models/improved_training_history.csv",

    # Predictions
    "models/test_predictions.csv",
    "models/improved_test_predictions.csv",

    # Evaluation
    "models/step31_model_comparison.csv",
    "models/step31_backtest.csv",

    # Benchmarks
    "models/step32_benchmark_results.csv",
    "models/step32_benchmark_backtest.csv",

    # Robustness
    "models/step33_robustness_results.csv",

    # Performance
    "models/step34_performance_metrics.csv",
    "models/step34_equity_curve.csv",
    "models/step34_sector_contribution.csv",
    "models/step34_yearly_performance.csv",

    # Diagnostics
    "models/diagnostic_feature_stats.csv",

    # Figures
    "reports/figures/01_tgsrn_equity_curve.png",
    "reports/figures/02_tgsrn_drawdown.png",
    "reports/figures/03_tgsrn_vs_benchmarks.png",
    "reports/figures/04_tgsrn_annual_performance.png",
    "reports/figures/05_sector_contribution.png",
    "reports/figures/07_topk_robustness.png",

    # Reports
    "reports/TGSRN_Final_Research_Report.md",
    "reports/TGSRN_Final_Research_Report.pdf",

]


print()
print("=" * 90)
print("RESEARCH ARTIFACT VALIDATION")
print("=" * 90)

missing_files = []

for relative_path in required_files:

    path = PROJECT_ROOT / relative_path

    if path.exists() and path.is_file():

        size = path.stat().st_size

        print(
            f"✓ {relative_path} "
            f"({size:,} bytes)"
        )

    else:

        print(
            f"✗ {relative_path} — MISSING"
        )

        missing_files.append(
            relative_path
        )


print()
print(
    f"Required artifacts: "
    f"{len(required_files)}"
)

print(
    f"Present: "
    f"{len(required_files) - len(missing_files)}"
)

print(
    f"Missing: "
    f"{len(missing_files)}"
)


# =========================================================
# README
# =========================================================

README = r"""# TGSRN — Temporal Graph Sector Rotation Network

## Quantitative Research Project

TGSRN is a graph-based quantitative research framework for forecasting
Indian equity sector returns and evaluating a systematic sector-rotation
strategy.

The project combines:

- sector-level financial features
- temporal modeling
- dynamic sector relationships
- graph-based neural modeling
- cross-sectional sector ranking
- systematic portfolio construction
- out-of-sample evaluation
- benchmark comparison
- robustness analysis
- risk analytics

> **Important:** The reported performance figures are historical backtest
> results and do not guarantee future investment performance.

---

## Research Objective

The objective is to determine whether a temporal graph representation of
Indian equity sectors can improve cross-sectional sector selection over
simple technical-ranking approaches.

The model forecasts sector returns over a:

**5-trading-day prediction horizon**

The forecasts are then ranked across the nine sectors.

The final strategy selects:

**Top 3 predicted sectors**

with equal portfolio weights and a:

**5-trading-day rebalance frequency.**

---

# Sector Universe

The model contains nine sector indices:

1. NIFTY AUTO
2. NIFTY BANK
3. NIFTY FMCG
4. NIFTY IT
5. NIFTY MEDIA
6. NIFTY METAL
7. NIFTY PHARMA
8. NIFTY PSU BANK
9. NIFTY REALTY

---

# Dataset

The model-ready dataset contains:

| Property | Value |
|---|---:|
| Source observations | 23,643 |
| Temporal samples | 2,562 |
| Sector nodes | 9 |
| Features / sector | 19 |
| Prediction horizon | 5 trading days |

## Chronological split

### Training

2016-01-21 → 2023-05-22

**1,793 samples**

### Validation

2023-05-23 → 2024-12-13

**384 samples**

### Test

2024-12-16 → 2026-07-13

**385 samples**

The temporal leakage check passed.

---

# Feature Engineering

The model uses 19 sector-level market features.

Major feature groups include:

### Momentum

- 5-day momentum
- 20-day momentum
- 60-day momentum
- 120-day momentum

### Relative Strength

- 5-day relative strength
- 20-day relative strength
- 60-day relative strength
- broader relative-strength measure

### Trend

- price vs MA20
- price vs MA50
- price vs MA200
- MA20 vs MA50
- MA50 vs MA200
- 20-day trend slope

### Risk

- 5-day volatility
- 20-day volatility
- 60-day volatility
- downside volatility

---

# Dynamic Graph Representation

Each sector is represented as a graph node.

Edges represent relationships between sector return series.

Therefore, the market is represented as a sequence of graphs rather than
as independent sector time series.

The final graph tensor has:

```text
Samples:     2,562
Nodes:       9
Graph size:  9 × 9

"""

# =========================================================
# WRITE README
# =========================================================

readme_path = PROJECT_ROOT / "README.md"

readme_path.write_text(
    README,
    encoding="utf-8"
)

print()
print("✓ README.md generated")
# =========================================================
# GITIGNORE
# =========================================================

GITIGNORE = """# Python
__pycache__/
*.py[cod]
*.pyo

# Virtual environments
.venv/
venv/
env/

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db

# Environment / secrets
.env
.env.*

# Python tooling
.pytest_cache/
.mypy_cache/

# Logs
*.log

# Temporary files
*.tmp

# Jupyter
.ipynb_checkpoints/

# Raw/local data
data/raw/

# OS-generated files
desktop.ini
"""

gitignore_path = PROJECT_ROOT / ".gitignore"

gitignore_path.write_text(
    GITIGNORE,
    encoding="utf-8"
)

print("✓ .gitignore generated")


# =========================================================
# REQUIREMENTS
# =========================================================

REQUIREMENTS = """numpy
pandas
torch
scikit-learn
matplotlib
reportlab
python-pptx
"""

requirements_path = PROJECT_ROOT / "requirements.txt"

requirements_path.write_text(
    REQUIREMENTS,
    encoding="utf-8"
)

print("✓ requirements.txt generated")
# =========================================================
# SOURCE VALIDATION
# =========================================================

print()
print("=" * 90)
print("SOURCE VALIDATION")
print("=" * 90)

if SRC_DIR.exists():

    python_files = list(
        SRC_DIR.rglob("*.py")
    )

    print(
        f"Python source files found: "
        f"{len(python_files)}"
    )

    for path in sorted(python_files)[:20]:

        relative = path.relative_to(
            PROJECT_ROOT
        )

        print(
            f"  ✓ {relative}"
        )

    if len(python_files) > 20:

        print(
            f"  ... and "
            f"{len(python_files) - 20} more"
        )

else:

    print("✗ src directory missing")


# =========================================================
# GITHUB FILE VALIDATION
# =========================================================

print()
print("=" * 90)
print("GITHUB FILE VALIDATION")
print("=" * 90)

github_files = [
    readme_path,
    gitignore_path,
    requirements_path,
]

github_failures = []

for path in github_files:

    if path.exists() and path.is_file():

        print(
            f"✓ {path.name} "
            f"({path.stat().st_size:,} bytes)"
        )

    else:

        print(
            f"✗ {path.name} — MISSING"
        )

        github_failures.append(
            path.name
        )


# =========================================================
# FINAL VALIDATION
# =========================================================

print()
print("=" * 90)
print("STEP 41 FINAL VALIDATION")
print("=" * 90)

if (
    not directory_failures
    and not missing_files
    and not github_failures
):

    print()
    print("✓ All required directories present.")
    print("✓ All research artifacts present.")
    print("✓ README.md present.")
    print("✓ .gitignore present.")
    print("✓ requirements.txt present.")
    print()
    print("STEP 41 STATUS: PASSED")

else:

    print()
    print("STEP 41 STATUS: FAILED")

    if directory_failures:

        print()
        print("Missing directories:")

        for item in directory_failures:
            print(f"  ✗ {item}")

    if missing_files:

        print()
        print("Missing research artifacts:")

        for item in missing_files:
            print(f"  ✗ {item}")

    if github_failures:

        print()
        print("Missing GitHub files:")

        for item in github_failures:
            print(f"  ✗ {item}")

    sys.exit(1)

print("=" * 90)