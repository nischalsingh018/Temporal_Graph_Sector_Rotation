"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Step 28 — Improved TGSRN

Improvements over baseline:
    1. Residual graph layers
    2. Layer normalization
    3. Stronger prediction head
    4. Cross-sectional ranking scores

The model outputs one score per sector.

Author: Nischal Singh
=========================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# CONFIGURATION
# =========================================================

NUM_FEATURES = 19
HIDDEN_DIM = 64
DROPOUT = 0.20


# =========================================================
# GRAPH CONVOLUTION
# =========================================================

class GraphConvolution(
    nn.Module
):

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
            adjacency
            + identity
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
            adjacency
            / degree
        )

        # -------------------------------------------------
        # Message passing
        # -------------------------------------------------

        messages = torch.bmm(
            adjacency,
            x,
        )

        return self.linear(
            messages
        )


# =========================================================
# IMPROVED TGSRN
# =========================================================

class ImprovedTGSRN(
    nn.Module
):

    def __init__(
        self,
        num_features=NUM_FEATURES,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    ):

        super().__init__()

        # -------------------------------------------------
        # Input projection
        # -------------------------------------------------

        self.input_projection = nn.Linear(
            num_features,
            hidden_dim,
        )

        # -------------------------------------------------
        # Graph layers
        # -------------------------------------------------

        self.gcn1 = GraphConvolution(
            hidden_dim,
            hidden_dim,
        )

        self.gcn2 = GraphConvolution(
            hidden_dim,
            hidden_dim,
        )

        # -------------------------------------------------
        # Normalization
        # -------------------------------------------------

        self.norm1 = nn.LayerNorm(
            hidden_dim
        )

        self.norm2 = nn.LayerNorm(
            hidden_dim
        )

        # -------------------------------------------------
        # Dropout
        # -------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )

        # -------------------------------------------------
        # Prediction head
        # -------------------------------------------------

        self.prediction_head = nn.Sequential(

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim // 2,
                1,
            ),
        )

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(
        self,
        x,
        adjacency,
    ):

        # -------------------------------------------------
        # Input projection
        # -------------------------------------------------

        x = self.input_projection(
            x
        )

        x = F.gelu(
            x
        )

        # -------------------------------------------------
        # Graph layer 1
        # -------------------------------------------------

        residual = x

        x = self.gcn1(
            x,
            adjacency,
        )

        x = F.gelu(
            x
        )

        x = self.norm1(
            x + residual
        )

        x = self.dropout(
            x
        )

        # -------------------------------------------------
        # Graph layer 2
        # -------------------------------------------------

        residual = x

        x = self.gcn2(
            x,
            adjacency,
        )

        x = F.gelu(
            x
        )

        x = self.norm2(
            x + residual
        )

        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        scores = self.prediction_head(
            x
        )

        scores = scores.squeeze(
            -1
        )

        # -------------------------------------------------
        # Cross-sectional centering
        # -------------------------------------------------

        scores = (
            scores
            - scores.mean(
                dim=1,
                keepdim=True,
            )
        )

        return scores


# =========================================================
# STEP 28 MODEL TEST
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 90)
    print(
        "TGSRN STEP 28 — IMPROVED MODEL TEST"
    )
    print("=" * 90)

    model = ImprovedTGSRN()

    # -----------------------------------------------------
    # Parameter count
    # -----------------------------------------------------

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Total parameters: "
        f"{parameters:,}"
    )

    # -----------------------------------------------------
    # Dummy inputs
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

    adjacency = (
        adjacency
        + adjacency.transpose(
            1,
            2,
        )
    ) / 2

    identity = torch.eye(
        9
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
    print(
        "FORWARD PASS TEST"
    )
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
        f"Shape correct: "
        f"{shape_correct}"
    )

    print(
        f"Predictions finite: "
        f"{finite}"
    )

    print("-" * 90)

    print(
        "Sample prediction:"
    )

    print(
        predictions[0]
    )

    print("=" * 90)

    if (
        shape_correct
        and finite
    ):

        print(
            "STEP 28 STATUS: PASSED"
        )

    else:

        print(
            "STEP 28 STATUS: FAILED"
        )

    print("=" * 90)
    