"""
Temporal Graph Sector Rotation Network (TGSRN)

Step 24 — Baseline Graph Neural Network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# CONFIG
# =========================================================

NUM_FEATURES = 19
HIDDEN_DIM = 64
DROPOUT = 0.20


# =========================================================
# GRAPH CONVOLUTION
# =========================================================

class GraphConvolution(nn.Module):

    def __init__(
        self,
        in_features,
        out_features,
    ):
        super().__init__()

        self.linear = nn.Linear(
            in_features,
            out_features,
        )

    def forward(
        self,
        x,
        adjacency,
    ):

        batch_size = x.size(0)
        num_nodes = x.size(1)

        # -------------------------------------------------
        # Self loops
        # -------------------------------------------------

        identity = torch.eye(
            num_nodes,
            device=x.device,
            dtype=x.dtype,
        )

        identity = identity.unsqueeze(0)

        identity = identity.expand(
            batch_size,
            -1,
            -1,
        )

        adjacency = (
            adjacency + identity
        )

        # -------------------------------------------------
        # Degree normalization
        # -------------------------------------------------

        degree = adjacency.sum(
            dim=-1,
            keepdim=True,
        )

        degree = torch.clamp(
            degree,
            min=1e-6,
        )

        adjacency = (
            adjacency / degree
        )

        # -------------------------------------------------
        # Message passing
        # -------------------------------------------------

        messages = torch.bmm(
            adjacency,
            x,
        )

        # -------------------------------------------------
        # Transformation
        # -------------------------------------------------

        output = self.linear(
            messages
        )

        return output


# =========================================================
# TGSRN
# =========================================================

class TGSRN(nn.Module):

    def __init__(
        self,
        num_features=NUM_FEATURES,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    ):
        super().__init__()

        self.gcn1 = GraphConvolution(
            num_features,
            hidden_dim,
        )

        self.gcn2 = GraphConvolution(
            hidden_dim,
            hidden_dim,
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.prediction_head = nn.Sequential(

            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim // 2,
                1,
            ),
        )

    def forward(
        self,
        x,
        adjacency,
    ):

        # Graph layer 1
        x = self.gcn1(
            x,
            adjacency,
        )

        x = F.relu(x)

        x = self.dropout(x)

        # Graph layer 2
        x = self.gcn2(
            x,
            adjacency,
        )

        x = F.relu(x)

        # Prediction
        x = self.prediction_head(x)

        # [batch, sectors, 1]
        # → [batch, sectors]
        x = x.squeeze(-1)

        return x


# =========================================================
# STEP 24 TEST
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print("TGSRN STEP 24 — MODEL TEST")
    print("=" * 90)

    # -----------------------------------------------------
    # Create model
    # -----------------------------------------------------

    model = TGSRN()

    print()
    print("MODEL:")
    print(model)

    # -----------------------------------------------------
    # Parameter count
    # -----------------------------------------------------

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print()
    print("-" * 90)
    print(
        f"Total parameters: {parameters:,}"
    )

    # -----------------------------------------------------
    # Dummy data matching our real dataset
    # -----------------------------------------------------

    x = torch.randn(
        8,
        9,
        19,
    )

    adjacency = torch.rand(
        8,
        9,
        9,
    )

    # Make graph symmetric
    adjacency = (
        adjacency
        + adjacency.transpose(
            1,
            2,
        )
    ) / 2

    # Remove self edges
    identity = torch.eye(
        9,
    ).unsqueeze(0)

    adjacency = (
        adjacency
        * (1 - identity)
    )

    # -----------------------------------------------------
    # Forward pass
    # -----------------------------------------------------

    model.eval()

    with torch.no_grad():

        predictions = model(
            x,
            adjacency,
        )

    # -----------------------------------------------------
    # Checks
    # -----------------------------------------------------

    print()
    print("=" * 90)
    print("FORWARD PASS TEST")
    print("=" * 90)

    print(
        f"Input X shape: "
        f"{tuple(x.shape)}"
    )

    print(
        f"Input A shape: "
        f"{tuple(adjacency.shape)}"
    )

    print(
        f"Prediction shape: "
        f"{tuple(predictions.shape)}"
    )

    print("-" * 90)

    shape_correct = (
        predictions.shape
        == (8, 9)
    )

    finite = bool(
        torch.isfinite(
            predictions
        ).all()
    )

    print(
        "Expected prediction shape: (8, 9)"
    )

    print(
        f"Shape correct: {shape_correct}"
    )

    print(
        f"Predictions finite: {finite}"
    )

    print("-" * 90)

    print("Sample prediction:")

    print(
        predictions[0]
    )

    print("=" * 90)

    if shape_correct and finite:

        print(
            "STEP 24 STATUS: PASSED"
        )

    else:

        print(
            "STEP 24 STATUS: FAILED"
        )

    print("=" * 90)