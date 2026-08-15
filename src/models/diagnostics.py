"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Step 27 — Baseline Model Diagnostics

Diagnoses why the baseline GNN produces weak
cross-sectional sector rankings.

Checks:
    1. Target distribution
    2. Target cross-sectional dispersion
    3. Prediction dispersion
    4. Prediction collapse
    5. Feature scale differences
    6. Per-feature statistics
    7. Naive zero-prediction baseline
    8. Model vs zero baseline
    9. Cross-sectional target structure

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.dataset import (
    load_feature_data,
    build_graph_tensor_dataset,
)

from src.models.split import (
    chronological_split,
)

from src.models.tgsrn import (
    TGSRN,
)


# =========================================================
# CONFIGURATION
# =========================================================

HORIZON = 5
HIDDEN_DIM = 64
DROPOUT = 0.20
BATCH_SIZE = 64


# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =========================================================
# CENTER PREDICTIONS
# =========================================================

def center_predictions(
    predictions: torch.Tensor,
) -> torch.Tensor:

    return (
        predictions
        - predictions.mean(
            dim=1,
            keepdim=True,
        )
    )


# =========================================================
# GENERATE PREDICTIONS
# =========================================================

def generate_predictions(
    model,
    x,
    adjacency,
):

    model.eval()

    outputs = []

    with torch.no_grad():

        for start in range(
            0,
            len(x),
            BATCH_SIZE,
        ):

            end = (
                start
                + BATCH_SIZE
            )

            batch_x = (
                x[start:end]
                .to(DEVICE)
            )

            batch_a = (
                adjacency[start:end]
                .to(DEVICE)
            )

            prediction = model(
                batch_x,
                batch_a,
            )

            prediction = (
                center_predictions(
                    prediction
                )
            )

            outputs.append(
                prediction.cpu()
            )

    return torch.cat(
        outputs,
        dim=0,
    )


# =========================================================
# BASIC STATISTICS
# =========================================================

def tensor_statistics(
    tensor: torch.Tensor,
) -> dict:

    array = (
        tensor
        .detach()
        .cpu()
        .numpy()
    )

    return {
        "mean": float(
            np.mean(array)
        ),
        "std": float(
            np.std(array)
        ),
        "min": float(
            np.min(array)
        ),
        "max": float(
            np.max(array)
        ),
        "median": float(
            np.median(array)
        ),
    }


# =========================================================
# CROSS-SECTIONAL DISPERSION
# =========================================================

def cross_sectional_dispersion(
    values: torch.Tensor,
) -> dict:
    """
    Measures how different the nine sectors are
    from one another on each date.
    """

    array = (
        values
        .detach()
        .cpu()
        .numpy()
    )

    daily_std = np.std(
        array,
        axis=1,
    )

    daily_range = (
        np.max(
            array,
            axis=1,
        )
        -
        np.min(
            array,
            axis=1,
        )
    )

    return {
        "mean_daily_std": float(
            np.mean(daily_std)
        ),
        "median_daily_std": float(
            np.median(daily_std)
        ),
        "mean_daily_range": float(
            np.mean(daily_range)
        ),
        "median_daily_range": float(
            np.median(daily_range)
        ),
    }


# =========================================================
# FEATURE STATISTICS
# =========================================================

def feature_statistics(
    x: torch.Tensor,
    feature_names,
) -> pd.DataFrame:

    array = (
        x
        .detach()
        .cpu()
        .numpy()
    )

    # Combine time and sectors.
    flat = array.reshape(
        -1,
        array.shape[-1],
    )

    records = []

    for index, feature in enumerate(
        feature_names
    ):

        values = flat[
            :,
            index
        ]

        records.append(
            {
                "feature": feature,
                "mean": np.mean(
                    values
                ),
                "std": np.std(
                    values
                ),
                "min": np.min(
                    values
                ),
                "max": np.max(
                    values
                ),
            }
        )

    result = pd.DataFrame(
        records
    )

    result[
        "scale_ratio"
    ] = (
        result["std"]
        /
        result["std"].median()
    )

    return result


# =========================================================
# REGRESSION METRICS
# =========================================================

def regression_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> dict:

    pred = (
        predictions
        .detach()
        .cpu()
        .numpy()
    )

    actual = (
        targets
        .detach()
        .cpu()
        .numpy()
    )

    mse = np.mean(
        (
            pred
            - actual
        ) ** 2
    )

    mae = np.mean(
        np.abs(
            pred
            - actual
        )
    )

    return {
        "mse": float(mse),
        "mae": float(mae),
    }


# =========================================================
# ZERO BASELINE
# =========================================================

def zero_baseline(
    targets: torch.Tensor,
) -> torch.Tensor:

    return torch.zeros_like(
        targets
    )


# =========================================================
# TARGET CROSS-SECTIONAL MEAN
# =========================================================

def target_mean_statistics(
    targets: torch.Tensor,
) -> dict:

    array = (
        targets
        .detach()
        .cpu()
        .numpy()
    )

    daily_means = np.mean(
        array,
        axis=1,
    )

    return {
        "mean": float(
            np.mean(daily_means)
        ),
        "std": float(
            np.std(daily_means)
        ),
        "min": float(
            np.min(daily_means)
        ),
        "max": float(
            np.max(daily_means)
        ),
    }


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    PROJECT_ROOT = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    DATA_FILE = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "sector_features_clean.csv"
    )

    MODEL_FILE = (
        PROJECT_ROOT
        / "models"
        / "tgsrn_best.pt"
    )

    REPORT_FILE = (
        PROJECT_ROOT
        / "models"
        / "diagnostic_feature_stats.csv"
    )

    # =====================================================
    # HEADER
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 27 — BASELINE DIAGNOSTICS"
    )
    print("=" * 90)

    print(
        f"Device: {DEVICE}"
    )

    # =====================================================
    # LOAD DATA
    # =====================================================

    print()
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
            horizon=HORIZON,
        )
    )

    print(
        "Creating chronological splits..."
    )

    splits = chronological_split(
        dataset
    )

    # =====================================================
    # TRAIN / TEST DATA
    # =====================================================

    train_x = splits[
        "train_x"
    ]

    train_y = splits[
        "train_y"
    ]

    test_x = splits[
        "test_x"
    ]

    test_a = splits[
        "test_a"
    ]

    test_y = splits[
        "test_y"
    ]

    # =====================================================
    # LOAD MODEL
    # =====================================================

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            f"Missing model checkpoint: "
            f"{MODEL_FILE}"
        )

    model = TGSRN(
        num_features=19,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        DEVICE
    )

    # =====================================================
    # PREDICTIONS
    # =====================================================

    print(
        "Generating test predictions..."
    )

    predictions = generate_predictions(
        model=model,
        x=test_x,
        adjacency=test_a,
    )

    # =====================================================
    # GLOBAL STATISTICS
    # =====================================================

    target_stats = tensor_statistics(
        test_y
    )

    prediction_stats = tensor_statistics(
        predictions
    )

    target_dispersion = (
        cross_sectional_dispersion(
            test_y
        )
    )

    prediction_dispersion = (
        cross_sectional_dispersion(
            predictions
        )
    )

    target_means = (
        target_mean_statistics(
            test_y
        )
    )

    # =====================================================
    # ZERO BASELINE
    # =====================================================

    zero_predictions = zero_baseline(
        test_y
    )

    model_metrics = regression_metrics(
        predictions,
        test_y,
    )

    zero_metrics = regression_metrics(
        zero_predictions,
        test_y,
    )

    # =====================================================
    # FEATURE STATISTICS
    # =====================================================

    feature_stats = feature_statistics(
        train_x,
        dataset[
            "feature_columns"
        ],
    )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_stats.to_csv(
        REPORT_FILE,
        index=False,
    )

    # =====================================================
    # PRINT RESULTS
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TARGET DISTRIBUTION"
    )
    print("=" * 90)

    print(
        f"Mean:   "
        f"{target_stats['mean']:.6f}"
    )

    print(
        f"Std:    "
        f"{target_stats['std']:.6f}"
    )

    print(
        f"Median: "
        f"{target_stats['median']:.6f}"
    )

    print(
        f"Min:    "
        f"{target_stats['min']:.6f}"
    )

    print(
        f"Max:    "
        f"{target_stats['max']:.6f}"
    )

    print("-" * 90)

    print(
        "Daily target cross-sectional mean:"
    )

    print(
        f"Mean: "
        f"{target_means['mean']:.6f}"
    )

    print(
        f"Std:  "
        f"{target_means['std']:.6f}"
    )

    print()
    print("=" * 90)
    print(
        "CROSS-SECTIONAL DISPERSION"
    )
    print("=" * 90)

    print(
        "TARGETS"
    )

    print(
        f"Mean daily std:   "
        f"{target_dispersion['mean_daily_std']:.6f}"
    )

    print(
        f"Mean daily range: "
        f"{target_dispersion['mean_daily_range']:.6f}"
    )

    print("-" * 90)

    print(
        "MODEL PREDICTIONS"
    )

    print(
        f"Mean daily std:   "
        f"{prediction_dispersion['mean_daily_std']:.6f}"
    )

    print(
        f"Mean daily range: "
        f"{prediction_dispersion['mean_daily_range']:.6f}"
    )

    dispersion_ratio = (
        prediction_dispersion[
            "mean_daily_std"
        ]
        /
        max(
            target_dispersion[
                "mean_daily_std"
            ],
            1e-12,
        )
    )

    print(
        f"Prediction/target dispersion ratio: "
        f"{dispersion_ratio:.4f}"
    )

    print()
    print("=" * 90)
    print(
        "PREDICTION DISTRIBUTION"
    )
    print("=" * 90)

    print(
        f"Mean:   "
        f"{prediction_stats['mean']:.8f}"
    )

    print(
        f"Std:    "
        f"{prediction_stats['std']:.8f}"
    )

    print(
        f"Min:    "
        f"{prediction_stats['min']:.8f}"
    )

    print(
        f"Max:    "
        f"{prediction_stats['max']:.8f}"
    )

    # =====================================================
    # BASELINE COMPARISON
    # =====================================================

    print()
    print("=" * 90)
    print(
        "MODEL VS ZERO BASELINE"
    )
    print("=" * 90)

    print(
        "TGSRN:"
    )

    print(
        f"MSE: {model_metrics['mse']:.6f}"
    )

    print(
        f"MAE: {model_metrics['mae']:.6f}"
    )

    print("-" * 90)

    print(
        "ZERO PREDICTION BASELINE:"
    )

    print(
        f"MSE: {zero_metrics['mse']:.6f}"
    )

    print(
        f"MAE: {zero_metrics['mae']:.6f}"
    )

    mse_improvement = (
        (
            zero_metrics["mse"]
            - model_metrics["mse"]
        )
        /
        zero_metrics["mse"]
    )

    print("-" * 90)

    print(
        f"MSE improvement vs zero: "
        f"{mse_improvement:.2%}"
    )

    # =====================================================
    # FEATURE SCALES
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TRAINING FEATURE SCALE DIAGNOSTICS"
    )
    print("=" * 90)

    display_stats = (
        feature_stats
        .sort_values(
            "std",
            ascending=False,
        )
    )

    print(
        display_stats.to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            ),
        )
    )

    print("-" * 90)

    max_std = float(
        feature_stats["std"].max()
    )

    min_positive_std = float(
        feature_stats.loc[
            feature_stats["std"] > 0,
            "std",
        ].min()
    )

    scale_difference = (
        max_std
        / min_positive_std
    )

    print(
        f"Largest feature std: "
        f"{max_std:.6f}"
    )

    print(
        f"Smallest non-zero feature std: "
        f"{min_positive_std:.6f}"
    )

    print(
        f"Feature scale difference: "
        f"{scale_difference:.2f}x"
    )

    print()
    print(
        "Feature statistics saved to:"
    )

    print(
        REPORT_FILE
    )

    # =====================================================
    # AUTOMATIC DIAGNOSIS
    # =====================================================

    print()
    print("=" * 90)
    print(
        "AUTOMATIC DIAGNOSIS"
    )
    print("=" * 90)

    collapse_detected = (
        dispersion_ratio
        < 0.10
    )

    scale_problem = (
        scale_difference
        > 10
    )

    zero_baseline_problem = (
        model_metrics["mse"]
        >= zero_metrics["mse"]
        * 0.98
    )

    print(
        f"Prediction collapse detected: "
        f"{collapse_detected}"
    )

    print(
        f"Large feature-scale imbalance: "
        f"{scale_problem}"
    )

    print(
        f"Model approximately zero-baseline: "
        f"{zero_baseline_problem}"
    )

    print("-" * 90)

    if collapse_detected:

        print(
            "Finding: Model predictions have "
            "insufficient cross-sectional dispersion."
        )

    if scale_problem:

        print(
            "Finding: Input features have materially "
            "different numerical scales."
        )

    if zero_baseline_problem:

        print(
            "Finding: Regression objective is allowing "
            "the model to converge near the zero forecast."
        )

    print("=" * 90)

    # =====================================================
    # FINAL STATUS
    # =====================================================

    finite_checks = (
        np.isfinite(
            feature_stats[
                [
                    "mean",
                    "std",
                    "min",
                    "max",
                ]
            ].to_numpy()
        ).all()
        and
        torch.isfinite(
            predictions
        ).all()
    )

    if finite_checks:

        print(
            "STEP 27 STATUS: PASSED"
        )

    else:

        print(
            "STEP 27 STATUS: FAILED"
        )

    print("=" * 90)