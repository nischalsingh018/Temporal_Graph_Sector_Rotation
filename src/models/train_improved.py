"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Step 29 — Improved Model Training

Improvements:
    • Training-set feature normalization
    • Cross-sectional ranking loss
    • Regression + ranking objective
    • Chronological train/validation split
    • Early stopping
    • Best-model checkpoint
    • Training history

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

from src.models.dataset import (
    load_feature_data,
    build_graph_tensor_dataset,
)

from src.models.split import (
    chronological_split,
)

from src.models.tgsrn_improved import (
    ImprovedTGSRN,
)


# =========================================================
# CONFIGURATION
# =========================================================

HORIZON = 5

HIDDEN_DIM = 64
DROPOUT = 0.20

BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

EPOCHS = 100
PATIENCE = 12

RANKING_WEIGHT = 1.0

SEED = 42


# =========================================================
# RANDOM SEED
# =========================================================

torch.manual_seed(SEED)
np.random.seed(SEED)


# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =========================================================
# FEATURE NORMALIZATION
# =========================================================

def fit_feature_scaler(
    x: torch.Tensor,
):
    """
    Fit normalization statistics using TRAINING DATA ONLY.

    x shape:
        (samples, sectors, features)
    """

    mean = x.mean(
        dim=(0, 1),
        keepdim=True,
    )

    std = x.std(
        dim=(0, 1),
        keepdim=True,
    )

    std = torch.clamp(
        std,
        min=1e-6,
    )

    return mean, std


def apply_feature_scaler(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
):
    """
    Apply training-set normalization.
    """

    return (
        x - mean
    ) / std


# =========================================================
# RANKING LOSS
# =========================================================

def pairwise_ranking_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
):
    """
    Cross-sectional pairwise ranking loss.

    For each date:

        if target_i > target_j

    then the model should satisfy:

        prediction_i > prediction_j

    Uses a soft-margin ranking objective.
    """

    losses = []

    num_sectors = (
        predictions.size(1)
    )

    for i in range(
        num_sectors
    ):

        for j in range(
            i + 1,
            num_sectors,
        ):

            target_difference = (
                targets[:, i]
                - targets[:, j]
            )

            prediction_difference = (
                predictions[:, i]
                - predictions[:, j]
            )

            # Ignore extremely tiny target differences.
            mask = (
                torch.abs(
                    target_difference
                )
                > 1e-6
            )

            if not mask.any():
                continue

            sign = torch.sign(
                target_difference[
                    mask
                ]
            )

            score_difference = (
                prediction_difference[
                    mask
                ]
            )

            loss = F.softplus(
                -sign
                * score_difference
            )

            losses.append(
                loss.mean()
            )

    if not losses:

        return torch.tensor(
            0.0,
            device=predictions.device,
            requires_grad=True,
        )

    return torch.stack(
        losses
    ).mean()


# =========================================================
# COMBINED LOSS
# =========================================================

def combined_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
):
    """
    Regression + cross-sectional ranking loss.
    """

    regression = F.mse_loss(
        predictions,
        targets,
    )

    ranking = pairwise_ranking_loss(
        predictions,
        targets,
    )

    total = (
        regression
        + RANKING_WEIGHT
        * ranking
    )

    return (
        total,
        regression,
        ranking,
    )


# =========================================================
# DATA LOADER
# =========================================================

def create_loader(
    x,
    adjacency,
    y,
    shuffle,
):
    dataset = TensorDataset(
        x,
        adjacency,
        y,
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=False,
    )


# =========================================================
# TRAIN ONE EPOCH
# =========================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
):

    model.train()

    total_loss = 0.0
    total_regression = 0.0
    total_ranking = 0.0
    batches = 0

    for x, adjacency, y in loader:

        x = x.to(
            DEVICE
        )

        adjacency = adjacency.to(
            DEVICE
        )

        y = y.to(
            DEVICE
        )

        optimizer.zero_grad()

        predictions = model(
            x,
            adjacency,
        )

        loss, regression, ranking = (
            combined_loss(
                predictions,
                y,
            )
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        total_loss += (
            loss.item()
        )

        total_regression += (
            regression.item()
        )

        total_ranking += (
            ranking.item()
        )

        batches += 1

    return {
        "loss": (
            total_loss
            / batches
        ),
        "regression": (
            total_regression
            / batches
        ),
        "ranking": (
            total_ranking
            / batches
        ),
    }


# =========================================================
# VALIDATION
# =========================================================

def evaluate(
    model,
    loader,
):

    model.eval()

    total_loss = 0.0
    total_regression = 0.0
    total_ranking = 0.0

    batches = 0

    with torch.no_grad():

        for x, adjacency, y in loader:

            x = x.to(
                DEVICE
            )

            adjacency = adjacency.to(
                DEVICE
            )

            y = y.to(
                DEVICE
            )

            predictions = model(
                x,
                adjacency,
            )

            loss, regression, ranking = (
                combined_loss(
                    predictions,
                    y,
                )
            )

            total_loss += (
                loss.item()
            )

            total_regression += (
                regression.item()
            )

            total_ranking += (
                ranking.item()
            )

            batches += 1

    return {
        "loss": (
            total_loss
            / batches
        ),
        "regression": (
            total_regression
            / batches
        ),
        "ranking": (
            total_ranking
            / batches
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

    MODEL_DIR = (
        PROJECT_ROOT
        / "models"
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CHECKPOINT_FILE = (
        MODEL_DIR
        / "tgsrn_improved_best.pt"
    )

    HISTORY_FILE = (
        MODEL_DIR
        / "improved_training_history.csv"
    )

    # =====================================================
    # HEADER
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 29 — IMPROVED MODEL TRAINING"
    )
    print("=" * 90)

    print(
        f"Device: {DEVICE}"
    )

    print(
        f"Epochs: {EPOCHS}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"Learning rate: {LEARNING_RATE}"
    )

    print(
        f"Ranking weight: {RANKING_WEIGHT}"
    )

    print(
        f"Early stopping patience: {PATIENCE}"
    )

    print("-" * 90)

    # =====================================================
    # LOAD DATA
    # =====================================================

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

    train_x = splits[
        "train_x"
    ]

    train_a = splits[
        "train_a"
    ]

    train_y = splits[
        "train_y"
    ]

    val_x = splits[
        "val_x"
    ]

    val_a = splits[
        "val_a"
    ]

    val_y = splits[
        "val_y"
    ]

    # =====================================================
    # NORMALIZATION
    # =====================================================

    print()
    print(
        "Fitting feature scaler on "
        "TRAINING DATA ONLY..."
    )

    scaler_mean, scaler_std = (
        fit_feature_scaler(
            train_x
        )
    )

    train_x = apply_feature_scaler(
        train_x,
        scaler_mean,
        scaler_std,
    )

    val_x = apply_feature_scaler(
        val_x,
        scaler_mean,
        scaler_std,
    )

    print(
        "Feature normalization: READY"
    )

    print(
        f"Normalized train mean: "
        f"{train_x.mean().item():.6f}"
    )

    print(
        f"Normalized train std: "
        f"{train_x.std().item():.6f}"
    )

    # =====================================================
    # DATA LOADERS
    # =====================================================

    train_loader = create_loader(
        train_x,
        train_a,
        train_y,
        shuffle=True,
    )

    val_loader = create_loader(
        val_x,
        val_a,
        val_y,
        shuffle=False,
    )

    print()
    print(
        f"Training samples: "
        f"{len(train_x)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_x)}"
    )

    print(
        f"Training batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(val_loader)}"
    )

    # =====================================================
    # MODEL
    # =====================================================

    model = ImprovedTGSRN(
        num_features=19,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    )

    model = model.to(
        DEVICE
    )

    # =====================================================
    # OPTIMIZER
    # =====================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # =====================================================
    # SCHEDULER
    # =====================================================

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )
    )

    # =====================================================
    # TRAINING
    # =====================================================

    print()
    print("=" * 90)
    print(
        "IMPROVED TRAINING STARTED"
    )
    print("=" * 90)

    history = []

    best_val_loss = float(
        "inf"
    )

    best_epoch = 0

    best_state = None

    epochs_without_improvement = 0

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        train_metrics = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
            )
        )

        val_metrics = evaluate(
            model,
            val_loader,
        )

        scheduler.step(
            val_metrics["loss"]
        )

        learning_rate = (
            optimizer.param_groups[
                0
            ]["lr"]
        )

        record = {
            "epoch": epoch,
            "train_loss": (
                train_metrics["loss"]
            ),
            "train_regression": (
                train_metrics[
                    "regression"
                ]
            ),
            "train_ranking": (
                train_metrics[
                    "ranking"
                ]
            ),
            "val_loss": (
                val_metrics["loss"]
            ),
            "val_regression": (
                val_metrics[
                    "regression"
                ]
            ),
            "val_ranking": (
                val_metrics[
                    "ranking"
                ]
            ),
            "learning_rate": (
                learning_rate
            ),
        }

        history.append(
            record
        )

        if (
            val_metrics["loss"]
            < best_val_loss
        ):

            best_val_loss = (
                val_metrics["loss"]
            )

            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            marker = "★ BEST"

        else:

            epochs_without_improvement += 1

            marker = ""

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: "
            f"{train_metrics['loss']:.6f} | "
            f"Train Reg: "
            f"{train_metrics['regression']:.6f} | "
            f"Train Rank: "
            f"{train_metrics['ranking']:.6f} | "
            f"Val Loss: "
            f"{val_metrics['loss']:.6f} | "
            f"Val Reg: "
            f"{val_metrics['regression']:.6f} | "
            f"Val Rank: "
            f"{val_metrics['ranking']:.6f} | "
            f"LR: "
            f"{learning_rate:.6f} "
            f"{marker}"
        )

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print()
            print(
                "Early stopping triggered."
            )

            break

    # =====================================================
    # RESTORE BEST MODEL
    # =====================================================

    if best_state is None:

        raise RuntimeError(
            "No valid model checkpoint "
            "was produced."
        )

    model.load_state_dict(
        best_state
    )

    # =====================================================
    # SAVE CHECKPOINT
    # =====================================================

    checkpoint = {
        "model_state_dict": (
            model.state_dict()
        ),
        "best_epoch": best_epoch,
        "best_validation_loss": (
            best_val_loss
        ),
        "horizon": HORIZON,
        "num_features": 19,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "ranking_weight": (
            RANKING_WEIGHT
        ),
        "feature_mean": (
            scaler_mean.cpu()
        ),
        "feature_std": (
            scaler_std.cpu()
        ),
        "feature_columns": (
            dataset[
                "feature_columns"
            ]
        ),
    }

    torch.save(
        checkpoint,
        CHECKPOINT_FILE,
    )

    # =====================================================
    # SAVE HISTORY
    # =====================================================

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        HISTORY_FILE,
        index=False,
    )

    # =====================================================
    # FINAL OUTPUT
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN IMPROVED TRAINING COMPLETE"
    )
    print("=" * 90)

    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print(
        "Model checkpoint:"
    )

    print(
        CHECKPOINT_FILE
    )

    print(
        "Training history:"
    )

    print(
        HISTORY_FILE
    )

    print("-" * 90)

    print(
        f"Training samples: "
        f"{len(train_x)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_x)}"
    )

    print(
        f"Feature normalization: "
        f"TRAINING DATA ONLY"
    )

    print(
        f"Ranking loss weight: "
        f"{RANKING_WEIGHT}"
    )

    print("=" * 90)

    # =====================================================
    # STATUS
    # =====================================================

    if (
        np.isfinite(
            best_val_loss
        )
        and
        CHECKPOINT_FILE.exists()
        and
        HISTORY_FILE.exists()
    ):

        print(
            "STEP 29 STATUS: PASSED"
        )

    else:

        print(
            "STEP 29 STATUS: FAILED"
        )

    print("=" * 90)
    