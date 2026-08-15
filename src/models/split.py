"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Chronological Train / Validation / Test Split

Creates leakage-safe chronological splits from the
model-ready graph tensor dataset.

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import torch


# =========================================================
# CONFIGURATION
# =========================================================

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# =========================================================
# VALIDATE RATIOS
# =========================================================

def validate_split_ratios(
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> None:
    """
    Ensure split ratios are valid.
    """

    total = (
        train_ratio
        + validation_ratio
        + test_ratio
    )

    if abs(total - 1.0) > 1e-8:
        raise ValueError(
            "Train, validation and test ratios "
            "must sum to 1.0."
        )

    if (
        train_ratio <= 0
        or validation_ratio <= 0
        or test_ratio <= 0
    ):
        raise ValueError(
            "All split ratios must be greater than zero."
        )


# =========================================================
# CHRONOLOGICAL SPLIT
# =========================================================

def chronological_split(
    dataset: dict,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
) -> dict:
    """
    Split the graph tensor dataset chronologically.

    No shuffling is performed.

    Returns:

        train_x
        train_a
        train_y

        val_x
        val_a
        val_y

        test_x
        test_a
        test_y

        train_dates
        val_dates
        test_dates
    """

    validate_split_ratios(
        train_ratio,
        validation_ratio,
        test_ratio,
    )

    x = dataset["x"]
    adjacency = dataset["adjacency"]
    y = dataset["y"]
    dates = dataset["dates"]

    n = len(x)

    if not (
        len(adjacency)
        == len(y)
        == len(dates)
        == n
    ):
        raise ValueError(
            "Dataset tensors and dates are not aligned."
        )

    if n < 10:
        raise ValueError(
            "Dataset is too small for a chronological split."
        )

    # -----------------------------------------------------
    # Split boundaries
    # -----------------------------------------------------

    train_end = int(
        n * train_ratio
    )

    validation_end = (
        train_end
        + int(
            n * validation_ratio
        )
    )

    # -----------------------------------------------------
    # Safety correction
    # -----------------------------------------------------

    if train_end <= 0:
        raise ValueError(
            "Training set is empty."
        )

    if validation_end <= train_end:
        raise ValueError(
            "Validation set is empty."
        )

    if validation_end >= n:
        validation_end = n - 1

    # -----------------------------------------------------
    # Chronological slices
    # -----------------------------------------------------

    train_x = x[
        :train_end
    ]

    train_a = adjacency[
        :train_end
    ]

    train_y = y[
        :train_end
    ]

    val_x = x[
        train_end:validation_end
    ]

    val_a = adjacency[
        train_end:validation_end
    ]

    val_y = y[
        train_end:validation_end
    ]

    test_x = x[
        validation_end:
    ]

    test_a = adjacency[
        validation_end:
    ]

    test_y = y[
        validation_end:
    ]

    train_dates = dates[
        :train_end
    ]

    val_dates = dates[
        train_end:validation_end
    ]

    test_dates = dates[
        validation_end:
    ]

    # -----------------------------------------------------
    # Validate split sizes
    # -----------------------------------------------------

    if len(train_x) == 0:
        raise ValueError(
            "Training split contains zero samples."
        )

    if len(val_x) == 0:
        raise ValueError(
            "Validation split contains zero samples."
        )

    if len(test_x) == 0:
        raise ValueError(
            "Test split contains zero samples."
        )

    # -----------------------------------------------------
    # Validate chronological ordering
    # -----------------------------------------------------

    if not (
        train_dates[-1]
        < val_dates[0]
        <= val_dates[-1]
        < test_dates[0]
    ):
        raise ValueError(
            "Chronological ordering of splits failed."
        )

    # -----------------------------------------------------
    # Check tensor alignment
    # -----------------------------------------------------

    for name, tensors, split_dates in [
        (
            "train",
            (
                train_x,
                train_a,
                train_y,
            ),
            train_dates,
        ),
        (
            "validation",
            (
                val_x,
                val_a,
                val_y,
            ),
            val_dates,
        ),
        (
            "test",
            (
                test_x,
                test_a,
                test_y,
            ),
            test_dates,
        ),
    ]:

        if not (
            len(tensors[0])
            == len(tensors[1])
            == len(tensors[2])
            == len(split_dates)
        ):
            raise ValueError(
                f"{name} split is not aligned."
            )

    return {
        "train_x": train_x,
        "train_a": train_a,
        "train_y": train_y,

        "val_x": val_x,
        "val_a": val_a,
        "val_y": val_y,

        "test_x": test_x,
        "test_a": test_a,
        "test_y": test_y,

        "train_dates": train_dates,
        "val_dates": val_dates,
        "test_dates": test_dates,

        "sectors": dataset["sectors"],
        "feature_columns": dataset[
            "feature_columns"
        ],
        "horizon": dataset[
            "horizon"
        ],
    }


# =========================================================
# MAIN TEST
# =========================================================

if __name__ == "__main__":

    from src.models.dataset import (
        load_feature_data,
        build_graph_tensor_dataset,
    )

    PROJECT_ROOT = (
        Path(__file__).resolve().parents[2]
    )

    DATA_FILE = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "sector_features_clean.csv"
    )

    print(
        "Loading model-ready sector data..."
    )

    data = load_feature_data(
        DATA_FILE
    )

    print(
        f"Rows: {len(data)}"
    )

    print(
        "Building graph tensor dataset..."
    )

    dataset = (
        build_graph_tensor_dataset(
            data=data,
            horizon=5,
        )
    )

    print(
        f"Total samples: "
        f"{len(dataset['x'])}"
    )

    # -----------------------------------------------------
    # Split
    # -----------------------------------------------------

    splits = chronological_split(
        dataset
    )

    train_x = splits["train_x"]
    train_a = splits["train_a"]
    train_y = splits["train_y"]

    val_x = splits["val_x"]
    val_a = splits["val_a"]
    val_y = splits["val_y"]

    test_x = splits["test_x"]
    test_a = splits["test_a"]
    test_y = splits["test_y"]

    train_dates = splits[
        "train_dates"
    ]

    val_dates = splits[
        "val_dates"
    ]

    test_dates = splits[
        "test_dates"
    ]

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    print("\n")
    print("=" * 90)
    print(
        "TGSRN CHRONOLOGICAL DATA SPLIT"
    )
    print("=" * 90)

    print(
        f"Total samples: "
        f"{len(dataset['x'])}"
    )

    print("-" * 90)

    print(
        "TRAINING SET"
    )

    print(
        f"Samples: "
        f"{len(train_x)}"
    )

    print(
        f"Date range: "
        f"{train_dates[0]} → "
        f"{train_dates[-1]}"
    )

    print(
        f"X shape: "
        f"{tuple(train_x.shape)}"
    )

    print(
        f"A shape: "
        f"{tuple(train_a.shape)}"
    )

    print(
        f"y shape: "
        f"{tuple(train_y.shape)}"
    )

    print("-" * 90)

    print(
        "VALIDATION SET"
    )

    print(
        f"Samples: "
        f"{len(val_x)}"
    )

    print(
        f"Date range: "
        f"{val_dates[0]} → "
        f"{val_dates[-1]}"
    )

    print(
        f"X shape: "
        f"{tuple(val_x.shape)}"
    )

    print(
        f"A shape: "
        f"{tuple(val_a.shape)}"
    )

    print(
        f"y shape: "
        f"{tuple(val_y.shape)}"
    )

    print("-" * 90)

    print(
        "TEST SET"
    )

    print(
        f"Samples: "
        f"{len(test_x)}"
    )

    print(
        f"Date range: "
        f"{test_dates[0]} → "
        f"{test_dates[-1]}"
    )

    print(
        f"X shape: "
        f"{tuple(test_x.shape)}"
    )

    print(
        f"A shape: "
        f"{tuple(test_a.shape)}"
    )

    print(
        f"y shape: "
        f"{tuple(test_y.shape)}"
    )

    print("-" * 90)

    # -----------------------------------------------------
    # Leakage check
    # -----------------------------------------------------

    no_leakage = (
        train_dates[-1]
        < val_dates[0]
        and
        val_dates[-1]
        < test_dates[0]
    )

    print(
        "Temporal leakage check:",
        "PASSED" if no_leakage else "FAILED",
    )

    # -----------------------------------------------------
    # Finite checks
    # -----------------------------------------------------

    finite = all(
        torch.isfinite(tensor).all()
        for tensor in [
            train_x,
            train_a,
            train_y,
            val_x,
            val_a,
            val_y,
            test_x,
            test_a,
            test_y,
        ]
    )

    print(
        "All tensors finite:",
        bool(finite),
    )

    # -----------------------------------------------------
    # Final status
    # -----------------------------------------------------

    print("-" * 90)

    if (
        no_leakage
        and finite
    ):
        print(
            "STEP 23 STATUS: PASSED"
        )
    else:
        print(
            "STEP 23 STATUS: FAILED"
        )

    print("=" * 90)