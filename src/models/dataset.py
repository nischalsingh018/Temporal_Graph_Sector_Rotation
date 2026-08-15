"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Graph Tensor Dataset

Converts the cleaned sector feature dataset and dynamic
top-k sector graphs into model-ready tensors.

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


# =========================================================
# CONFIGURATION
# =========================================================

WINDOW = 60
TOP_K = 3

FEATURE_COLUMNS = [
    "relative_strength",
    "relative_strength_5d",
    "relative_strength_20d",
    "relative_strength_60d",
    "momentum_5d",
    "momentum_20d",
    "momentum_60d",
    "momentum_120d",
    "volatility_5d",
    "volatility_20d",
    "volatility_60d",
    "downside_volatility_20d",
    "downside_volatility_60d",
    "price_vs_ma20",
    "price_vs_ma50",
    "price_vs_ma200",
    "ma20_vs_ma50",
    "ma50_vs_ma200",
    "trend_slope_20d",
]


# =========================================================
# LOAD DATA
# =========================================================

def load_feature_data(
    file_path: Path,
) -> pd.DataFrame:
    """
    Load the model-ready sector feature dataset.
    """

    data = pd.read_csv(
        file_path,
        parse_dates=["Date"],
    )

    data = (
        data
        .sort_values(
            ["Date", "sector"]
        )
        .reset_index(drop=True)
    )

    required_columns = [
        "Date",
        "sector",
        "sector_close",
        *FEATURE_COLUMNS,
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return data


# =========================================================
# BUILD FEATURE TENSORS
# =========================================================

def build_feature_tensor(
    data: pd.DataFrame,
) -> tuple[
    torch.Tensor,
    list,
    list,
]:
    """
    Convert sector features into a tensor.

    Output shape:

        [time, sectors, features]
    """

    dates = sorted(
        data["Date"].unique()
    )

    sectors = sorted(
        data["sector"].unique()
    )

    feature_matrices = []
    valid_dates = []

    for date in dates:

        daily = data[
            data["Date"] == date
        ]

        daily = daily.set_index(
            "sector"
        )

        # Require every sector
        if not all(
            sector in daily.index
            for sector in sectors
        ):
            continue

        daily = daily.loc[
            sectors
        ]

        values = daily[
            FEATURE_COLUMNS
        ].to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(
            values
        ).all():
            continue

        feature_matrices.append(
            values
        )

        valid_dates.append(
            pd.Timestamp(date)
        )

    if not feature_matrices:
        raise ValueError(
            "No valid feature dates found."
        )

    tensor = torch.tensor(
        np.stack(
            feature_matrices
        ),
        dtype=torch.float32,
    )

    return (
        tensor,
        valid_dates,
        sectors,
    )


# =========================================================
# BUILD FUTURE TARGET
# =========================================================

def build_future_relative_target(
    data: pd.DataFrame,
    valid_dates: list,
    sectors: list,
    horizon: int = 5,
) -> tuple[
    torch.Tensor,
    list,
]:
    """
    Build future relative-performance targets.

    For each origin date t:

        future_return =
            price[t+h] / price[t] - 1

    Target:

        sector future return
        minus cross-sectional mean future return

    This creates a relative sector-rotation target.
    """

    prices = (
        data
        .pivot(
            index="Date",
            columns="sector",
            values="sector_close",
        )
        .sort_index()
    )

    prices = prices[
        sectors
    ]

    targets = []
    target_dates = []

    for date in valid_dates:

        date = pd.Timestamp(date)

        if date not in prices.index:
            continue

        position = prices.index.get_loc(
            date
        )

        if isinstance(
            position,
            slice,
        ):
            position = (
                position.stop - 1
            )

        future_position = (
            position + horizon
        )

        if (
            future_position
            >= len(prices)
        ):
            continue

        current_prices = (
            prices.iloc[position]
        )

        future_prices = (
            prices.iloc[future_position]
        )

        future_returns = (
            future_prices
            / current_prices
            - 1.0
        )

        relative_returns = (
            future_returns
            - future_returns.mean()
        )

        values = (
            relative_returns
            .to_numpy(
                dtype=np.float32
            )
        )

        if not np.isfinite(
            values
        ).all():
            continue

        targets.append(
            values
        )

        target_dates.append(
            date
        )

    if not targets:
        raise ValueError(
            "Unable to construct future targets."
        )

    return (
        torch.tensor(
            np.stack(targets),
            dtype=torch.float32,
        ),
        target_dates,
    )


# =========================================================
# DYNAMIC GRAPH BUILDER
# =========================================================

def build_dynamic_adjacency(
    data: pd.DataFrame,
    dates: list,
    sectors: list,
    window: int = WINDOW,
    top_k: int = TOP_K,
) -> torch.Tensor:
    """
    Build a dynamic signed top-k adjacency tensor.

    Output shape:

        [time, sectors, sectors]

    Edge weights are rolling correlations.
    """

    prices = (
        data
        .pivot(
            index="Date",
            columns="sector",
            values="sector_close",
        )
        .sort_index()
    )

    prices = prices[
        sectors
    ]

    returns = (
        prices
        .pct_change()
        .dropna()
    )

    adjacency_matrices = []
    adjacency_dates = []

    for date in dates:

        date = pd.Timestamp(date)

        if date not in returns.index:
            continue

        position = returns.index.get_loc(
            date
        )

        if isinstance(
            position,
            slice,
        ):
            position = (
                position.stop - 1
            )

        start = (
            position
            - window
            + 1
        )

        if start < 0:
            continue

        rolling_data = (
            returns.iloc[
                start : position + 1
            ]
        )

        if len(rolling_data) < window:
            continue

        correlation = (
            rolling_data.corr()
        )

        matrix = correlation.to_numpy(
            dtype=np.float32
        )

        n = len(sectors)

        adjacency = np.zeros(
            (n, n),
            dtype=np.float32,
        )

        # -------------------------------------------------
        # Select top-k absolute correlations
        # -------------------------------------------------

        for i in range(n):

            candidates = []

            for j in range(n):

                if i == j:
                    continue

                value = matrix[
                    i, j
                ]

                if not np.isfinite(
                    value
                ):
                    continue

                candidates.append(
                    (
                        abs(value),
                        j,
                    )
                )

            candidates.sort(
                reverse=True
            )

            selected = candidates[
                :top_k
            ]

            for _, j in selected:

                adjacency[
                    i, j
                ] = matrix[
                    i, j
                ]

        # -------------------------------------------------
        # Symmetrize graph
        # -------------------------------------------------

        for i in range(n):

            for j in range(
                i + 1,
                n,
            ):

                if (
                    adjacency[i, j]
                    != 0
                    or adjacency[j, i]
                    != 0
                ):

                    if (
                        abs(
                            adjacency[i, j]
                        )
                        >=
                        abs(
                            adjacency[j, i]
                        )
                    ):
                        value = (
                            adjacency[i, j]
                        )
                    else:
                        value = (
                            adjacency[j, i]
                        )

                    adjacency[
                        i, j
                    ] = value

                    adjacency[
                        j, i
                    ] = value

        np.fill_diagonal(
            adjacency,
            0.0,
        )

        adjacency_matrices.append(
            adjacency
        )

        adjacency_dates.append(
            date
        )

    if not adjacency_matrices:
        raise ValueError(
            "Unable to construct dynamic graphs."
        )

    return (
        torch.tensor(
            np.stack(
                adjacency_matrices
            ),
            dtype=torch.float32,
        ),
        adjacency_dates,
    )
# =========================================================
# BUILD COMPLETE GRAPH DATASET
# =========================================================

def build_graph_tensor_dataset(
    data: pd.DataFrame,
    horizon: int = 5,
) -> dict:
    """
    Build the complete graph tensor dataset.

    Every sample satisfies:

        X[t]
        A[t]
        y[t -> t+horizon]

    using the exact same origin date t.
    """

    # -----------------------------------------------------
    # Build feature tensor
    # -----------------------------------------------------

    (
        features,
        feature_dates,
        sectors,
    ) = build_feature_tensor(
        data
    )

    feature_date_map = {
        pd.Timestamp(date): i
        for i, date in enumerate(
            feature_dates
        )
    }

    # -----------------------------------------------------
    # Build dynamic graphs
    # -----------------------------------------------------

    (
        adjacency,
        graph_dates,
    ) = build_dynamic_adjacency(
        data=data,
        dates=feature_dates,
        sectors=sectors,
        window=WINDOW,
        top_k=TOP_K,
    )

    adjacency_date_map = {
        pd.Timestamp(date): i
        for i, date in enumerate(
            graph_dates
        )
    }

    # -----------------------------------------------------
    # Build future targets
    # -----------------------------------------------------

    (
        targets,
        target_dates,
    ) = build_future_relative_target(
        data=data,
        valid_dates=feature_dates,
        sectors=sectors,
        horizon=horizon,
    )

    target_date_map = {
        pd.Timestamp(date): i
        for i, date in enumerate(
            target_dates
        )
    }

    # -----------------------------------------------------
    # EXPLICIT DATE INTERSECTION
    # -----------------------------------------------------

    common_dates = sorted(
        set(feature_date_map)
        & set(adjacency_date_map)
        & set(target_date_map)
    )

    if not common_dates:
        raise ValueError(
            "No common dates between features, "
            "graphs, and targets."
        )

    # -----------------------------------------------------
    # Date-based indices
    # -----------------------------------------------------

    feature_indices = [
        feature_date_map[date]
        for date in common_dates
    ]

    adjacency_indices = [
        adjacency_date_map[date]
        for date in common_dates
    ]

    target_indices = [
        target_date_map[date]
        for date in common_dates
    ]

    # -----------------------------------------------------
    # Align tensors
    # -----------------------------------------------------

    features = features[
        feature_indices
    ]

    adjacency = adjacency[
        adjacency_indices
    ]

    targets = targets[
        target_indices
    ]

    # -----------------------------------------------------
    # Final safety checks
    # -----------------------------------------------------

    if not (
        len(features)
        == len(adjacency)
        == len(targets)
        == len(common_dates)
    ):
        raise ValueError(
            "Temporal tensor alignment failed."
        )

    if features.shape[0] != adjacency.shape[0]:
        raise ValueError(
            "Feature and adjacency sample counts differ."
        )

    if features.shape[0] != targets.shape[0]:
        raise ValueError(
            "Feature and target sample counts differ."
        )

    if not torch.isfinite(
        features
    ).all():
        raise ValueError(
            "Feature tensor contains non-finite values."
        )

    if not torch.isfinite(
        adjacency
    ).all():
        raise ValueError(
            "Adjacency tensor contains non-finite values."
        )

    if not torch.isfinite(
        targets
    ).all():
        raise ValueError(
            "Target tensor contains non-finite values."
        )

    return {
        "x": features,
        "adjacency": adjacency,
        "y": targets,
        "dates": common_dates,
        "sectors": sectors,
        "feature_columns": FEATURE_COLUMNS,
        "horizon": horizon,
    }


# =========================================================
# MAIN TEST
# =========================================================

if __name__ == "__main__":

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

    # -----------------------------------------------------
    # Build dataset
    # -----------------------------------------------------

    dataset = build_graph_tensor_dataset(
        data=data,
        horizon=5,
    )

    x = dataset["x"]
    adjacency = dataset["adjacency"]
    y = dataset["y"]
    dates = dataset["dates"]
    sectors = dataset["sectors"]

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print("\n")
    print("=" * 90)
    print(
        "TGSRN GRAPH TENSOR DATASET"
    )
    print("=" * 90)

    print(
        f"Samples: {len(x)}"
    )

    print(
        f"Sectors: {len(sectors)}"
    )

    print(
        f"Features per sector: "
        f"{x.shape[2]}"
    )

    print(
        f"Feature tensor shape: "
        f"{tuple(x.shape)}"
    )

    print(
        f"Adjacency tensor shape: "
        f"{tuple(adjacency.shape)}"
    )

    print(
        f"Target tensor shape: "
        f"{tuple(y.shape)}"
    )

    print(
        f"Date range: "
        f"{dates[0]} → {dates[-1]}"
    )

    print(
        f"Prediction horizon: "
        f"{dataset['horizon']} trading days"
    )

    print("-" * 90)

    # -----------------------------------------------------
    # Finite checks
    # -----------------------------------------------------

    print(
        "Feature tensor finite:",
        bool(
            torch.isfinite(x).all()
        ),
    )

    print(
        "Adjacency tensor finite:",
        bool(
            torch.isfinite(
                adjacency
            ).all()
        ),
    )

    print(
        "Target tensor finite:",
        bool(
            torch.isfinite(y).all()
        ),
    )

    print("-" * 90)

    # -----------------------------------------------------
    # Alignment check
    # -----------------------------------------------------

    aligned = (
        len(x)
        == len(adjacency)
        == len(y)
        == len(dates)
    )

    print(
        "X / A / y aligned:",
        aligned,
    )

    if not aligned:
        raise ValueError(
            "X / A / y are NOT aligned."
        )

    print("-" * 90)

    # -----------------------------------------------------
    # Shape checks
    # -----------------------------------------------------

    print(
        "X dimensions:",
        x.ndim,
    )

    print(
        "A dimensions:",
        adjacency.ndim,
    )

    print(
        "y dimensions:",
        y.ndim,
    )

    print("-" * 90)

    # -----------------------------------------------------
    # Latest tensors
    # -----------------------------------------------------

    print(
        "Latest origin date:"
    )

    print(
        dates[-1]
    )

    print("-" * 90)

    print(
        "Latest feature tensor:"
    )

    print(
        x[-1]
    )

    print("-" * 90)

    print(
        "Latest adjacency matrix:"
    )

    print(
        adjacency[-1]
    )

    print("-" * 90)

    print(
        "Latest target:"
    )

    print(
        y[-1]
    )

    print("=" * 90)