"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Step 30 — Improved Model Out-of-Sample Evaluation

Compares:
    1. Baseline TGSRN
    2. Improved TGSRN

Using the exact same chronological test set.

Metrics:
    • MSE
    • MAE
    • Directional accuracy
    • Spearman rank correlation
    • Top-1 hit rate
    • Bottom-1 hit rate
    • Top-3 realized return
    • Bottom-3 realized return
    • Top-3 vs Bottom-3 spread
    • Positive spread ratio
    • Cross-sectional prediction dispersion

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

from src.models.tgsrn_improved import (
    ImprovedTGSRN,
)


# =========================================================
# CONFIGURATION
# =========================================================

HORIZON = 5

NUM_FEATURES = 19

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
# LOAD MODEL
# =========================================================

def load_baseline_model(
    model_file,
):

    model = TGSRN(
        num_features=NUM_FEATURES,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    )

    checkpoint = torch.load(
        model_file,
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

    model.eval()

    return model


def load_improved_model(
    model_file,
):

    checkpoint = torch.load(
        model_file,
        map_location=DEVICE,
        weights_only=False,
    )

    model = ImprovedTGSRN(
        num_features=checkpoint.get(
            "num_features",
            NUM_FEATURES,
        ),
        hidden_dim=checkpoint.get(
            "hidden_dim",
            HIDDEN_DIM,
        ),
        dropout=checkpoint.get(
            "dropout",
            DROPOUT,
        ),
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    feature_mean = checkpoint[
        "feature_mean"
    ].to(
        DEVICE
    )

    feature_std = checkpoint[
        "feature_std"
    ].to(
        DEVICE
    )

    return (
        model,
        feature_mean,
        feature_std,
    )


# =========================================================
# PREDICTIONS
# =========================================================

def generate_predictions(
    model,
    x,
    adjacency,
    feature_mean=None,
    feature_std=None,
    normalize=False,
):

    model.eval()

    predictions = []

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

            batch_x = x[
                start:end
            ].to(
                DEVICE
            )

            batch_a = adjacency[
                start:end
            ].to(
                DEVICE
            )

            # -------------------------------------------------
            # Improved model normalization
            # -------------------------------------------------

            if normalize:

                batch_x = (
                    batch_x
                    - feature_mean
                ) / feature_std

            output = model(
                batch_x,
                batch_a,
            )

            predictions.append(
                output.cpu()
            )

    return torch.cat(
        predictions,
        dim=0,
    )


# =========================================================
# MSE
# =========================================================

def mse(
    predictions,
    actual,
):

    return float(
        np.mean(
            (
                predictions
                - actual
            ) ** 2
        )
    )


# =========================================================
# MAE
# =========================================================

def mae(
    predictions,
    actual,
):

    return float(
        np.mean(
            np.abs(
                predictions
                - actual
            )
        )
    )


# =========================================================
# DIRECTIONAL ACCURACY
# =========================================================

def directional_accuracy(
    predictions,
    actual,
):

    predicted_sign = (
        np.sign(
            predictions
        )
    )

    actual_sign = (
        np.sign(
            actual
        )
    )

    return float(
        np.mean(
            predicted_sign
            == actual_sign
        )
        * 100
    )


# =========================================================
# SPEARMAN RANK CORRELATION
# =========================================================

def spearman_rank(
    predictions,
    actual,
):

    correlations = []

    for i in range(
        len(predictions)
    ):

        pred = predictions[
            i
        ]

        true = actual[
            i
        ]

        pred_rank = (
            pd.Series(
                pred
            )
            .rank()
            .to_numpy()
        )

        true_rank = (
            pd.Series(
                true
            )
            .rank()
            .to_numpy()
        )

        if (
            np.std(pred_rank)
            == 0
            or
            np.std(true_rank)
            == 0
        ):

            continue

        correlation = np.corrcoef(
            pred_rank,
            true_rank,
        )[0, 1]

        if np.isfinite(
            correlation
        ):

            correlations.append(
                correlation
            )

    if not correlations:

        return 0.0

    return float(
        np.mean(
            correlations
        )
    )


# =========================================================
# TOP / BOTTOM HIT RATE
# =========================================================

def top_bottom_hit_rates(
    predictions,
    actual,
):

    top_hits = 0
    bottom_hits = 0

    total = len(
        predictions
    )

    for i in range(
        total
    ):

        predicted_top = int(
            np.argmax(
                predictions[i]
            )
        )

        actual_top = int(
            np.argmax(
                actual[i]
            )
        )

        predicted_bottom = int(
            np.argmin(
                predictions[i]
            )
        )

        actual_bottom = int(
            np.argmin(
                actual[i]
            )
        )

        if (
            predicted_top
            == actual_top
        ):

            top_hits += 1

        if (
            predicted_bottom
            == actual_bottom
        ):

            bottom_hits += 1

    return (
        top_hits / total * 100,
        bottom_hits / total * 100,
    )


# =========================================================
# TOP / BOTTOM 3
# =========================================================

def portfolio_metrics(
    predictions,
    actual,
):

    top3_returns = []
    bottom3_returns = []

    positive_spreads = 0

    for i in range(
        len(predictions)
    ):

        top_indices = np.argsort(
            predictions[i]
        )[-3:]

        bottom_indices = np.argsort(
            predictions[i]
        )[:3]

        top_return = np.mean(
            actual[
                i,
                top_indices,
            ]
        )

        bottom_return = np.mean(
            actual[
                i,
                bottom_indices,
            ]
        )

        top3_returns.append(
            top_return
        )

        bottom3_returns.append(
            bottom_return
        )

        if (
            top_return
            > bottom_return
        ):

            positive_spreads += 1

    top3_average = np.mean(
        top3_returns
    )

    bottom3_average = np.mean(
        bottom3_returns
    )

    spread = (
        top3_average
        - bottom3_average
    )

    positive_ratio = (
        positive_spreads
        /
        len(predictions)
        * 100
    )

    return (
        top3_average,
        bottom3_average,
        spread,
        positive_ratio,
    )


# =========================================================
# CROSS-SECTIONAL DISPERSION
# =========================================================

def prediction_dispersion(
    predictions,
):

    daily_std = np.std(
        predictions,
        axis=1,
    )

    daily_range = (
        np.max(
            predictions,
            axis=1,
        )
        -
        np.min(
            predictions,
            axis=1,
        )
    )

    return (
        float(
            np.mean(
                daily_std
            )
        ),
        float(
            np.mean(
                daily_range
            )
        ),
    )


# =========================================================
# EVALUATE MODEL
# =========================================================

def evaluate_model(
    name,
    predictions,
    actual,
):

    predictions = np.asarray(
        predictions
    )

    actual = np.asarray(
        actual
    )

    metrics = {}

    metrics[
        "MSE"
    ] = mse(
        predictions,
        actual,
    )

    metrics[
        "MAE"
    ] = mae(
        predictions,
        actual,
    )

    metrics[
        "Directional Accuracy"
    ] = directional_accuracy(
        predictions,
        actual,
    )

    metrics[
        "Spearman"
    ] = spearman_rank(
        predictions,
        actual,
    )

    (
        metrics[
            "Top-1 Hit Rate"
        ],
        metrics[
            "Bottom-1 Hit Rate"
        ],
    ) = top_bottom_hit_rates(
        predictions,
        actual,
    )

    (
        metrics[
            "Top-3 Average Return"
        ],
        metrics[
            "Bottom-3 Average Return"
        ],
        metrics[
            "Top-3 Bottom-3 Spread"
        ],
        metrics[
            "Positive Spread Ratio"
        ],
    ) = portfolio_metrics(
        predictions,
        actual,
    )

    (
        metrics[
            "Prediction Daily Std"
        ],
        metrics[
            "Prediction Daily Range"
        ],
    ) = prediction_dispersion(
        predictions
    )

    return metrics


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

    BASELINE_MODEL_FILE = (
        PROJECT_ROOT
        / "models"
        / "tgsrn_best.pt"
    )

    IMPROVED_MODEL_FILE = (
        PROJECT_ROOT
        / "models"
        / "tgsrn_improved_best.pt"
    )

    OUTPUT_FILE = (
        PROJECT_ROOT
        / "models"
        / "improved_test_predictions.csv"
    )

    # =====================================================
    # HEADER
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 30 — OUT-OF-SAMPLE COMPARISON"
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

    print(
        f"Total samples: "
        f"{len(dataset['dates'])}"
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

    sectors = dataset[
        "sectors"
    ]

    print()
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
    # LOAD BASELINE
    # =====================================================

    print()
    print(
        "Loading baseline model..."
    )

    baseline_model = (
        load_baseline_model(
            BASELINE_MODEL_FILE
        )
    )

    # =====================================================
    # LOAD IMPROVED
    # =====================================================

    print(
        "Loading improved model..."
    )

    (
        improved_model,
        feature_mean,
        feature_std,
    ) = load_improved_model(
        IMPROVED_MODEL_FILE
    )

    # =====================================================
    # GENERATE BASELINE PREDICTIONS
    # =====================================================

    print()
    print(
        "Generating baseline predictions..."
    )

    baseline_predictions = (
        generate_predictions(
            model=baseline_model,
            x=test_x,
            adjacency=test_a,
            normalize=False,
        )
        .numpy()
    )

    # =====================================================
    # GENERATE IMPROVED PREDICTIONS
    # =====================================================

    print(
        "Generating improved predictions..."
    )

    improved_predictions = (
        generate_predictions(
            model=improved_model,
            x=test_x,
            adjacency=test_a,
            feature_mean=feature_mean,
            feature_std=feature_std,
            normalize=True,
        )
        .numpy()
    )

    actual = (
        test_y
        .numpy()
    )

    # =====================================================
    # FINITE CHECK
    # =====================================================

    if not np.isfinite(
        baseline_predictions
    ).all():

        raise ValueError(
            "Baseline predictions "
            "contain non-finite values."
        )

    if not np.isfinite(
        improved_predictions
    ).all():

        raise ValueError(
            "Improved predictions "
            "contain non-finite values."
        )

    # =====================================================
    # EVALUATE
    # =====================================================

    baseline_metrics = evaluate_model(
        "Baseline",
        baseline_predictions,
        actual,
    )

    improved_metrics = evaluate_model(
        "Improved",
        improved_predictions,
        actual,
    )

    # =====================================================
    # PRINT BASELINE
    # =====================================================

    print()
    print("=" * 90)
    print(
        "BASELINE TGSRN RESULTS"
    )
    print("=" * 90)

    print(
        f"MSE: "
        f"{baseline_metrics['MSE']:.6f}"
    )

    print(
        f"MAE: "
        f"{baseline_metrics['MAE']:.6f}"
    )

    print(
        f"Directional accuracy: "
        f"{baseline_metrics['Directional Accuracy']:.2f}%"
    )

    print(
        f"Mean Spearman rank correlation: "
        f"{baseline_metrics['Spearman']:.4f}"
    )

    print(
        f"Top-1 sector hit rate: "
        f"{baseline_metrics['Top-1 Hit Rate']:.2f}%"
    )

    print(
        f"Bottom-1 sector hit rate: "
        f"{baseline_metrics['Bottom-1 Hit Rate']:.2f}%"
    )

    print(
        f"Top-3 average realized return: "
        f"{baseline_metrics['Top-3 Average Return'] * 100:.4f}%"
    )

    print(
        f"Bottom-3 average realized return: "
        f"{baseline_metrics['Bottom-3 Average Return'] * 100:.4f}%"
    )

    print(
        f"Top-3 vs Bottom-3 spread: "
        f"{baseline_metrics['Top-3 Bottom-3 Spread'] * 100:.4f}%"
    )

    print(
        f"Positive spread ratio: "
        f"{baseline_metrics['Positive Spread Ratio']:.2f}%"
    )

    print(
        f"Prediction daily std: "
        f"{baseline_metrics['Prediction Daily Std']:.6f}"
    )

    # =====================================================
    # PRINT IMPROVED
    # =====================================================

    print()
    print("=" * 90)
    print(
        "IMPROVED TGSRN RESULTS"
    )
    print("=" * 90)

    print(
        f"MSE: "
        f"{improved_metrics['MSE']:.6f}"
    )

    print(
        f"MAE: "
        f"{improved_metrics['MAE']:.6f}"
    )

    print(
        f"Directional accuracy: "
        f"{improved_metrics['Directional Accuracy']:.2f}%"
    )

    print(
        f"Mean Spearman rank correlation: "
        f"{improved_metrics['Spearman']:.4f}"
    )

    print(
        f"Top-1 sector hit rate: "
        f"{improved_metrics['Top-1 Hit Rate']:.2f}%"
    )

    print(
        f"Bottom-1 sector hit rate: "
        f"{improved_metrics['Bottom-1 Hit Rate']:.2f}%"
    )

    print(
        f"Top-3 average realized return: "
        f"{improved_metrics['Top-3 Average Return'] * 100:.4f}%"
    )

    print(
        f"Bottom-3 average realized return: "
        f"{improved_metrics['Bottom-3 Average Return'] * 100:.4f}%"
    )

    print(
        f"Top-3 vs Bottom-3 spread: "
        f"{improved_metrics['Top-3 Bottom-3 Spread'] * 100:.4f}%"
    )

    print(
        f"Positive spread ratio: "
        f"{improved_metrics['Positive Spread Ratio']:.2f}%"
    )

    print(
        f"Prediction daily std: "
        f"{improved_metrics['Prediction Daily Std']:.6f}"
    )

    # =====================================================
    # COMPARISON
    # =====================================================

    print()
    print("=" * 90)
    print(
        "BASELINE vs IMPROVED"
    )
    print("=" * 90)

    comparison_metrics = [
        (
            "MSE",
            False,
        ),
        (
            "MAE",
            False,
        ),
        (
            "Directional Accuracy",
            True,
        ),
        (
            "Spearman",
            True,
        ),
        (
            "Top-1 Hit Rate",
            True,
        ),
        (
            "Bottom-1 Hit Rate",
            True,
        ),
        (
            "Top-3 Bottom-3 Spread",
            True,
        ),
        (
            "Positive Spread Ratio",
            True,
        ),
        (
            "Prediction Daily Std",
            None,
        ),
    ]

    print(
        f"{'Metric':<30}"
        f"{'Baseline':>15}"
        f"{'Improved':>15}"
        f"{'Change':>15}"
    )

    print("-" * 75)

    for metric, higher_is_better in (
        comparison_metrics
    ):

        baseline_value = (
            baseline_metrics[
                metric
            ]
        )

        improved_value = (
            improved_metrics[
                metric
            ]
        )

        change = (
            improved_value
            - baseline_value
        )

        print(
            f"{metric:<30}"
            f"{baseline_value:>15.6f}"
            f"{improved_value:>15.6f}"
            f"{change:>15.6f}"
        )

    # =====================================================
    # LATEST OBSERVATION
    # =====================================================

    latest_index = -1

    latest_date = test_dates[
        latest_index
    ]

    latest_prediction = (
        improved_predictions[
            latest_index
        ]
    )

    latest_actual = (
        actual[
            latest_index
        ]
    )

    predicted_order = np.argsort(
        latest_prediction
    )[::-1]

    print()
    print("=" * 90)
    print(
        "LATEST IMPROVED MODEL OBSERVATION"
    )
    print("=" * 90)

    print(
        f"Date: {latest_date}"
    )

    print("-" * 90)

    latest_records = []

    for rank, sector_index in enumerate(
        predicted_order,
        start=1,
    ):

        latest_records.append(
            {
                "sector": sectors[
                    sector_index
                ],
                "prediction": (
                    latest_prediction[
                        sector_index
                    ]
                ),
                "actual": (
                    latest_actual[
                        sector_index
                    ]
                ),
                "predicted_rank": rank,
            }
        )

    latest_df = pd.DataFrame(
        latest_records
    )

    print(
        latest_df.to_string(
            index=False
        )
    )

    # =====================================================
    # SAVE PREDICTIONS
    # =====================================================

    records = []

    for sample_index, date in enumerate(
        test_dates
    ):

        for sector_index, sector in enumerate(
            sectors
        ):

            records.append(
                {
                    "Date": date,
                    "sector": sector,
                    "prediction": (
                        improved_predictions[
                            sample_index,
                            sector_index,
                        ]
                    ),
                    "actual": (
                        actual[
                            sample_index,
                            sector_index,
                        ]
                    ),
                }
            )

    prediction_df = pd.DataFrame(
        records
    )

    prediction_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print(
        "Improved predictions saved to:"
    )

    print(
        OUTPUT_FILE
    )

    # =====================================================
    # FINAL STATUS
    # =====================================================

    print()
    print("=" * 90)

    if (
        len(
            improved_predictions
        )
        == len(actual)
        and
        np.isfinite(
            improved_predictions
        ).all()
        and
        np.isfinite(
            actual
        ).all()
        and
        OUTPUT_FILE.exists()
    ):

        print(
            "STEP 30 STATUS: PASSED"
        )

    else:

        print(
            "STEP 30 STATUS: FAILED"
        )

    print("=" * 90)