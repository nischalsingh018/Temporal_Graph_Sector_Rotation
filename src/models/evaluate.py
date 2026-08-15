"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Step 26 — Out-of-Sample Evaluation

Evaluates the trained baseline GNN on the completely
unseen chronological test set.

Metrics:
    • MSE
    • MAE
    • Directional Accuracy
    • Spearman Rank Correlation
    • Top-1 Sector Hit Rate
    • Bottom-1 Sector Hit Rate
    • Top-vs-Bottom Spread

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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

TOP_K = 3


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
# SPEARMAN CORRELATION
# =========================================================

def spearman_correlation(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """
    Calculate average cross-sectional Spearman
    rank correlation across test dates.
    """

    correlations = []

    for pred, target in zip(
        predictions,
        targets,
    ):

        pred_rank = (
            pd.Series(pred)
            .rank()
            .to_numpy()
        )

        target_rank = (
            pd.Series(target)
            .rank()
            .to_numpy()
        )

        pred_std = np.std(
            pred_rank
        )

        target_std = np.std(
            target_rank
        )

        if (
            pred_std == 0
            or target_std == 0
        ):
            continue

        correlation = np.corrcoef(
            pred_rank,
            target_rank,
        )[0, 1]

        correlations.append(
            correlation
        )

    if not correlations:
        return float("nan")

    return float(
        np.mean(correlations)
    )


# =========================================================
# DIRECTIONAL ACCURACY
# =========================================================

def directional_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """
    Percentage of sector predictions where the
    predicted sign matches the realized sign.
    """

    pred_sign = (
        predictions >= 0
    )

    target_sign = (
        targets >= 0
    )

    correct = (
        pred_sign
        == target_sign
    )

    return float(
        correct.mean()
    )


# =========================================================
# TOP SECTOR HIT RATE
# =========================================================

def top_sector_hit_rate(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """
    Percentage of dates where the model's predicted
    #1 sector is actually the #1 realized sector.
    """

    hits = 0

    total = len(predictions)

    for pred, target in zip(
        predictions,
        targets,
    ):

        predicted_top = int(
            np.argmax(pred)
        )

        actual_top = int(
            np.argmax(target)
        )

        if predicted_top == actual_top:
            hits += 1

    return hits / total


# =========================================================
# BOTTOM SECTOR HIT RATE
# =========================================================

def bottom_sector_hit_rate(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """
    Percentage of dates where the model's predicted
    worst sector is actually the worst realized sector.
    """

    hits = 0

    total = len(predictions)

    for pred, target in zip(
        predictions,
        targets,
    ):

        predicted_bottom = int(
            np.argmin(pred)
        )

        actual_bottom = int(
            np.argmin(target)
        )

        if (
            predicted_bottom
            == actual_bottom
        ):
            hits += 1

    return hits / total


# =========================================================
# TOP VS BOTTOM SPREAD
# =========================================================

def top_bottom_spread(
    predictions: np.ndarray,
    targets: np.ndarray,
    k: int = 3,
) -> dict:
    """
    Simulates a simple cross-sectional strategy:

        Long predicted top-k sectors
        Short predicted bottom-k sectors

    Measures realized average spread.
    """

    long_returns = []

    short_returns = []

    spreads = []

    for pred, target in zip(
        predictions,
        targets,
    ):

        top_indices = np.argsort(
            pred
        )[-k:]

        bottom_indices = np.argsort(
            pred
        )[:k]

        long_return = np.mean(
            target[top_indices]
        )

        short_return = np.mean(
            target[bottom_indices]
        )

        spread = (
            long_return
            - short_return
        )

        long_returns.append(
            long_return
        )

        short_returns.append(
            short_return
        )

        spreads.append(
            spread
        )

    return {
        "average_long_return": float(
            np.mean(long_returns)
        ),
        "average_short_return": float(
            np.mean(short_returns)
        ),
        "average_spread": float(
            np.mean(spreads)
        ),
        "positive_spread_ratio": float(
            np.mean(
                np.array(spreads) > 0
            )
        ),
    }


# =========================================================
# MODEL PREDICTIONS
# =========================================================

def generate_predictions(
    model,
    x,
    adjacency,
):
    """
    Generate predictions without gradients.
    """

    model.eval()

    predictions = []

    with torch.no_grad():

        for start in range(
            0,
            len(x),
            64,
        ):

            end = start + 64

            batch_x = x[
                start:end
            ].to(DEVICE)

            batch_a = adjacency[
                start:end
            ].to(DEVICE)

            output = model(
                batch_x,
                batch_a,
            )

            output = center_predictions(
                output
            )

            predictions.append(
                output.cpu()
            )

    return torch.cat(
        predictions,
        dim=0,
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    # =====================================================
    # PATHS
    # =====================================================

    PROJECT_ROOT = (
        Path(__file__).resolve().parents[2]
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

    RESULTS_FILE = (
        PROJECT_ROOT
        / "models"
        / "test_predictions.csv"
    )

    # =====================================================
    # HEADER
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 26 — OUT-OF-SAMPLE EVALUATION"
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

    # =====================================================
    # BUILD DATASET
    # =====================================================

    print(
        "Building graph tensor dataset..."
    )

    dataset = (
        build_graph_tensor_dataset(
            data=data,
            horizon=HORIZON,
        )
    )

    # =====================================================
    # CHRONOLOGICAL SPLIT
    # =====================================================

    print(
        "Creating chronological splits..."
    )

    splits = chronological_split(
        dataset
    )

    test_x = splits[
        "test_x"
    ]

    test_a = splits[
        "test_a"
    ]

    test_y = splits[
        "test_y"
    ]

    test_dates = splits[
        "test_dates"
    ]

    # =====================================================
    # INFORMATION
    # =====================================================

    print()
    print("-" * 90)

    print(
        f"Test samples: "
        f"{len(test_x)}"
    )

    print(
        f"Test date range: "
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

    # =====================================================
    # LOAD MODEL
    # =====================================================

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n"
            f"{MODEL_FILE}"
        )

    print()
    print(
        "Loading trained model..."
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

    print(
        f"Best training epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"Validation loss: "
        f"{checkpoint.get('validation_loss', float('nan')):.6f}"
    )

    # =====================================================
    # GENERATE TEST PREDICTIONS
    # =====================================================

    print()
    print(
        "Generating test predictions..."
    )

    predictions = generate_predictions(
        model=model,
        x=test_x,
        adjacency=test_a,
    )

    predictions_np = (
        predictions.numpy()
    )

    targets_np = (
        test_y.numpy()
    )

    # =====================================================
    # FINITE CHECK
    # =====================================================

    predictions_finite = np.isfinite(
        predictions_np
    ).all()

    targets_finite = np.isfinite(
        targets_np
    ).all()

    # =====================================================
    # BASIC REGRESSION METRICS
    # =====================================================

    mse = float(
        np.mean(
            (
                predictions_np
                - targets_np
            ) ** 2
        )
    )

    mae = float(
        np.mean(
            np.abs(
                predictions_np
                - targets_np
            )
        )
    )

    # =====================================================
    # FINANCIAL METRICS
    # =====================================================

    direction = directional_accuracy(
        predictions_np,
        targets_np,
    )

    spearman = spearman_correlation(
        predictions_np,
        targets_np,
    )

    top_hit = top_sector_hit_rate(
        predictions_np,
        targets_np,
    )

    bottom_hit = bottom_sector_hit_rate(
        predictions_np,
        targets_np,
    )

    spread = top_bottom_spread(
        predictions_np,
        targets_np,
        k=TOP_K,
    )

    # =====================================================
    # SAVE PREDICTIONS
    # =====================================================

    sectors = list(
        dataset["sectors"]
    )

    prediction_records = []

    for i, date in enumerate(
        test_dates
    ):

        record = {
            "Date": date,
        }

        for j, sector in enumerate(
            sectors
        ):

            record[
                f"{sector}_pred"
            ] = predictions_np[
                i,
                j,
            ]

            record[
                f"{sector}_actual"
            ] = targets_np[
                i,
                j,
            ]

        prediction_records.append(
            record
        )

    predictions_df = pd.DataFrame(
        prediction_records
    )

    predictions_df.to_csv(
        RESULTS_FILE,
        index=False,
    )

    # =====================================================
    # RESULTS
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN TEST SET RESULTS"
    )
    print("=" * 90)

    print(
        f"Test samples: "
        f"{len(test_x)}"
    )

    print(
        f"Prediction horizon: "
        f"{HORIZON} trading days"
    )

    print("-" * 90)

    print(
        f"MSE: "
        f"{mse:.6f}"
    )

    print(
        f"MAE: "
        f"{mae:.6f}"
    )

    print(
        f"Directional accuracy: "
        f"{direction:.2%}"
    )

    print(
        f"Mean Spearman rank correlation: "
        f"{spearman:.4f}"
    )

    print(
        f"Top-1 sector hit rate: "
        f"{top_hit:.2%}"
    )

    print(
        f"Bottom-1 sector hit rate: "
        f"{bottom_hit:.2%}"
    )

    print("-" * 90)

    print(
        f"Top-{TOP_K} average realized return: "
        f"{spread['average_long_return']:.4%}"
    )

    print(
        f"Bottom-{TOP_K} average realized return: "
        f"{spread['average_short_return']:.4%}"
    )

    print(
        f"Top-{TOP_K} vs Bottom-{TOP_K} spread: "
        f"{spread['average_spread']:.4%}"
    )

    print(
        f"Positive spread ratio: "
        f"{spread['positive_spread_ratio']:.2%}"
    )

    print("-" * 90)

    print(
        f"Predictions finite: "
        f"{predictions_finite}"
    )

    print(
        f"Targets finite: "
        f"{targets_finite}"
    )

    print("-" * 90)

    print(
        "Predictions saved to:"
    )

    print(
        RESULTS_FILE
    )

    print("=" * 90)

    # =====================================================
    # SAMPLE LATEST PREDICTION
    # =====================================================

    print()
    print("=" * 90)
    print(
        "LATEST TEST OBSERVATION"
    )
    print("=" * 90)

    latest_index = -1

    latest_date = test_dates[
        latest_index
    ]

    print(
        f"Date: {latest_date}"
    )

    print("-" * 90)

    ranking = []

    for i, sector in enumerate(
        sectors
    ):

        ranking.append(
            {
                "sector": sector,
                "prediction": predictions_np[
                    latest_index,
                    i,
                ],
                "actual": targets_np[
                    latest_index,
                    i,
                ],
            }
        )

    ranking_df = (
        pd.DataFrame(ranking)
        .sort_values(
            "prediction",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    ranking_df[
        "predicted_rank"
    ] = (
        ranking_df.index + 1
    )

    print(
        ranking_df.to_string(
            index=False,
        )
    )

    print("=" * 90)

    # =====================================================
    # FINAL STATUS
    # =====================================================

    if (
        len(test_x) == 385
        and predictions_finite
        and targets_finite
        and np.isfinite(mse)
        and np.isfinite(mae)
        and np.isfinite(spearman)
    ):

        print(
            "STEP 26 STATUS: PASSED"
        )

    else:

        print(
            "STEP 26 STATUS: FAILED"
        )

    print("=" * 90)