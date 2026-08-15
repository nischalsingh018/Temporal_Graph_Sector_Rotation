"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Step 25 — Model Training Pipeline

Trains the baseline GNN using:

    • Chronological training data
    • Chronological validation data
    • Huber loss
    • AdamW optimizer
    • Gradient clipping
    • Early stopping
    • Best-model checkpointing

No temporal shuffling is used.

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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

BATCH_SIZE = 64

EPOCHS = 100

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4

PATIENCE = 12

GRADIENT_CLIP = 1.0

HIDDEN_DIM = 64

DROPOUT = 0.20

SEED = 42


# =========================================================
# REPRODUCIBILITY
# =========================================================

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =========================================================
# TRAINING LOSS
# =========================================================

LOSS_FUNCTION = nn.HuberLoss(
    delta=1.0
)


# =========================================================
# PREPARE DATALOADER
# =========================================================

def create_loader(
    x: torch.Tensor,
    adjacency: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
) -> DataLoader:
    """
    Create a DataLoader.

    IMPORTANT:
    shuffle=False preserves chronological ordering.
    """

    dataset = TensorDataset(
        x,
        adjacency,
        y,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return loader


# =========================================================
# CENTER PREDICTIONS
# =========================================================

def center_predictions(
    predictions: torch.Tensor,
) -> torch.Tensor:
    """
    Center sector predictions cross-sectionally.

    Since the target is relative sector performance,
    the prediction vector is centered so that the
    cross-sectional mean is approximately zero.
    """

    return (
        predictions
        - predictions.mean(
            dim=1,
            keepdim=True,
        )
    )


# =========================================================
# TRAIN ONE EPOCH
# =========================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Train model for one epoch.
    """

    model.train()

    total_loss = 0.0

    total_samples = 0

    for x, adjacency, y in loader:

        x = x.to(device)

        adjacency = adjacency.to(device)

        y = y.to(device)

        # -------------------------------------------------
        # Reset gradients
        # -------------------------------------------------

        optimizer.zero_grad()

        # -------------------------------------------------
        # Forward pass
        # -------------------------------------------------

        predictions = model(
            x,
            adjacency,
        )

        predictions = center_predictions(
            predictions
        )

        # -------------------------------------------------
        # Loss
        # -------------------------------------------------

        loss = LOSS_FUNCTION(
            predictions,
            y,
        )

        # -------------------------------------------------
        # Backpropagation
        # -------------------------------------------------

        loss.backward()

        # -------------------------------------------------
        # Gradient clipping
        # -------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP,
        )

        # -------------------------------------------------
        # Optimizer step
        # -------------------------------------------------

        optimizer.step()

        batch_size = x.size(0)

        total_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

    return (
        total_loss
        / total_samples
    )


# =========================================================
# VALIDATION
# =========================================================

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Evaluate model without gradient updates.
    """

    model.eval()

    total_loss = 0.0

    total_samples = 0

    with torch.no_grad():

        for x, adjacency, y in loader:

            x = x.to(device)

            adjacency = adjacency.to(device)

            y = y.to(device)

            predictions = model(
                x,
                adjacency,
            )

            predictions = center_predictions(
                predictions
            )

            loss = LOSS_FUNCTION(
                predictions,
                y,
            )

            batch_size = x.size(0)

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += batch_size

    return (
        total_loss
        / total_samples
    )


# =========================================================
# SAVE CHECKPOINT
# =========================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    validation_loss: float,
    path: Path,
) -> None:
    """
    Save the best model checkpoint.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": (
                model.state_dict()
            ),
            "optimizer_state_dict": (
                optimizer.state_dict()
            ),
            "train_loss": train_loss,
            "validation_loss": (
                validation_loss
            ),
            "config": {
                "horizon": HORIZON,
                "hidden_dim": HIDDEN_DIM,
                "dropout": DROPOUT,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE,
            },
        },
        path,
    )


# =========================================================
# MAIN TRAINING
# =========================================================

if __name__ == "__main__":

    # =====================================================
    # PROJECT PATHS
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

    MODEL_DIR = (
        PROJECT_ROOT
        / "models"
    )

    MODEL_FILE = (
        MODEL_DIR
        / "tgsrn_best.pt"
    )

    HISTORY_FILE = (
        MODEL_DIR
        / "training_history.csv"
    )

    # =====================================================
    # HEADER
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 25 — MODEL TRAINING"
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
        f"Weight decay: {WEIGHT_DECAY}"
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
    # BUILD GRAPH DATASET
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
        f"{len(dataset['x'])}"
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
    # DATALOADERS
    # =====================================================

    train_loader = create_loader(
        train_x,
        train_a,
        train_y,
        BATCH_SIZE,
    )

    val_loader = create_loader(
        val_x,
        val_a,
        val_y,
        BATCH_SIZE,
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

    model = TGSRN(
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
    # TRAINING STATE
    # =====================================================

    best_validation_loss = float(
        "inf"
    )

    best_epoch = 0

    patience_counter = 0

    history = []

    # =====================================================
    # TRAINING LOOP
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TRAINING STARTED"
    )
    print("=" * 90)

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=DEVICE,
        )

        validation_loss = evaluate(
            model=model,
            loader=val_loader,
            device=DEVICE,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": (
                    validation_loss
                ),
            }
        )

        # -------------------------------------------------
        # Improvement check
        # -------------------------------------------------

        improved = (
            validation_loss
            < best_validation_loss
        )

        if improved:

            best_validation_loss = (
                validation_loss
            )

            best_epoch = epoch

            patience_counter = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_loss,
                validation_loss=(
                    validation_loss
                ),
                path=MODEL_FILE,
            )

            status = "★ BEST"

        else:

            patience_counter += 1

            status = ""

        # -------------------------------------------------
        # Progress
        # -------------------------------------------------

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: "
            f"{train_loss:.6f} | "
            f"Val Loss: "
            f"{validation_loss:.6f} | "
            f"{status}"
        )

        # -------------------------------------------------
        # Early stopping
        # -------------------------------------------------

        if (
            patience_counter
            >= PATIENCE
        ):

            print()
            print(
                "Early stopping triggered."
            )

            break

    # =====================================================
    # SAVE TRAINING HISTORY
    # =====================================================

    history_df = pd.DataFrame(
        history
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_df.to_csv(
        HISTORY_FILE,
        index=False,
    )

    # =====================================================
    # LOAD BEST MODEL
    # =====================================================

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

    # =====================================================
    # FINAL VALIDATION
    # =====================================================

    best_validation_loss = evaluate(
        model=model,
        loader=val_loader,
        device=DEVICE,
    )

    # =====================================================
    # FINAL REPORT
    # =====================================================

    print()
    print("=" * 90)
    print(
        "TGSRN TRAINING COMPLETE"
    )
    print("=" * 90)

    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.6f}"
    )

    print(
        f"Model checkpoint:"
    )

    print(
        MODEL_FILE
    )

    print(
        f"Training history:"
    )

    print(
        HISTORY_FILE
    )

    print("-" * 90)

    print(
        "Training samples:",
        len(train_x),
    )

    print(
        "Validation samples:",
        len(val_x),
    )

    print("=" * 90)

    if (
        MODEL_FILE.exists()
        and HISTORY_FILE.exists()
    ):

        print(
            "STEP 25 STATUS: PASSED"
        )

    else:

        print(
            "STEP 25 STATUS: FAILED"
        )

    print("=" * 90)