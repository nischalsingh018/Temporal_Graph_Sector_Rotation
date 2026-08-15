"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Robust Dynamic Graph Builder

Supports:
1. Correlation-threshold graphs
2. Top-k graphs
3. Signed edge weights
4. Guaranteed minimum node connectivity

Author: Nischal Singh
=========================================================
"""

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_WINDOW = 60

DEFAULT_THRESHOLD = 0.30

DEFAULT_TOP_K = 3


# =========================================================
# ROLLING CORRELATION
# =========================================================

def rolling_correlation(
    returns: pd.DataFrame,
    date: pd.Timestamp,
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """
    Calculate the rolling correlation matrix ending at
    the requested date.
    """

    if date not in returns.index:
        raise ValueError(
            f"Date not found: {date}"
        )

    position = returns.index.get_loc(date)

    if isinstance(position, slice):
        position = position.stop - 1

    start = position - window + 1

    if start < 0:
        raise ValueError(
            f"Insufficient history for {date}. "
            f"Need {window} observations."
        )

    window_data = returns.iloc[
        start:position + 1
    ]

    return window_data.corr()


# =========================================================
# THRESHOLD GRAPH
# =========================================================

def build_threshold_graph(
    correlation: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """
    Build a signed threshold graph.

    Edges are retained when:

        |correlation| >= threshold

    Edge weights retain the original correlation sign
    and magnitude.
    """

    adjacency = correlation.copy()

    adjacency = adjacency.where(
        adjacency.abs() >= threshold,
        0.0,
    )

    matrix = adjacency.to_numpy(
        dtype=float,
        copy=True,
    )

    np.fill_diagonal(
        matrix,
        0.0,
    )

    return pd.DataFrame(
        matrix,
        index=correlation.index,
        columns=correlation.columns,
    )


# =========================================================
# TOP-K GRAPH
# =========================================================

def build_top_k_graph(
    correlation: pd.DataFrame,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """
    Build a signed top-k graph.

    For every sector, retain its strongest top-k
    absolute correlations.

    The sign and magnitude of each correlation are
    preserved.

    The final graph is symmetrized so that an edge is
    retained when either endpoint selects the other.
    """

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    sectors = correlation.index.tolist()

    n_nodes = len(sectors)

    matrix = np.zeros(
        (n_nodes, n_nodes),
        dtype=float,
    )

    correlation_values = (
        correlation.to_numpy(
            dtype=float
        )
    )

    for i in range(n_nodes):

        candidates = []

        for j in range(n_nodes):

            if i == j:
                continue

            candidates.append(
                (
                    abs(
                        correlation_values[
                            i, j
                        ]
                    ),
                    j,
                )
            )

        candidates.sort(
            key=lambda x: x[0],
            reverse=True,
        )

        selected = candidates[
            :top_k
        ]

        for _, j in selected:

            matrix[i, j] = (
                correlation_values[i, j]
            )

    # -----------------------------------------------------
    # Symmetrize graph
    # -----------------------------------------------------

    for i in range(n_nodes):

        for j in range(i + 1, n_nodes):

            if (
                matrix[i, j] != 0
                or matrix[j, i] != 0
            ):

                # Preserve the stronger relationship.
                if abs(matrix[i, j]) >= abs(
                    matrix[j, i]
                ):

                    value = matrix[i, j]

                else:

                    value = matrix[j, i]

                matrix[i, j] = value

                matrix[j, i] = value

    np.fill_diagonal(
        matrix,
        0.0,
    )

    return pd.DataFrame(
        matrix,
        index=sectors,
        columns=sectors,
    )


# =========================================================
# GRAPH STATISTICS
# =========================================================

def graph_statistics(
    adjacency: pd.DataFrame,
) -> dict:
    """
    Calculate graph structural statistics.
    """

    matrix = adjacency.to_numpy(
        dtype=float,
        copy=True,
    )

    degrees = np.count_nonzero(
        matrix,
        axis=1,
    )

    non_zero_edges = int(
        np.count_nonzero(matrix)
    )

    possible_edges = (
        matrix.shape[0]
        * (matrix.shape[0] - 1)
    )

    density = (
        non_zero_edges
        / possible_edges
        if possible_edges > 0
        else 0.0
    )

    return {
        "nodes": int(
            matrix.shape[0]
        ),
        "non_zero_edges": non_zero_edges,
        "positive_edges": int(
            np.sum(matrix > 0)
        ),
        "negative_edges": int(
            np.sum(matrix < 0)
        ),
        "density": density,
        "minimum_degree": int(
            degrees.min()
        ),
        "maximum_degree": int(
            degrees.max()
        ),
        "average_degree": float(
            degrees.mean()
        ),
        "isolated_nodes": int(
            np.sum(degrees == 0)
        ),
    }


# =========================================================
# MAIN TEST
# =========================================================

def compare_historical_graphs(
    returns: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """
    Compare threshold and top-k graph structures across
    the complete historical period.
    """

    records = []

    valid_dates = returns.index[
        window - 1:
    ]

    for date in valid_dates:

        correlation = rolling_correlation(
            returns=returns,
            date=date,
            window=window,
        )

        # ---------------------------------------------
        # Threshold graph
        # ---------------------------------------------

        threshold_graph = (
            build_threshold_graph(
                correlation=correlation,
                threshold=threshold,
            )
        )

        threshold_stats = (
            graph_statistics(
                threshold_graph
            )
        )

        # ---------------------------------------------
        # Top-k graph
        # ---------------------------------------------

        top_k_graph = build_top_k_graph(
            correlation=correlation,
            top_k=top_k,
        )

        top_k_stats = (
            graph_statistics(
                top_k_graph
            )
        )

        records.append(
            {
                "Date": date,

                "threshold_density":
                    threshold_stats[
                        "density"
                    ],

                "threshold_isolated":
                    threshold_stats[
                        "isolated_nodes"
                    ],

                "threshold_edges":
                    threshold_stats[
                        "non_zero_edges"
                    ],

                "top_k_density":
                    top_k_stats[
                        "density"
                    ],

                "top_k_isolated":
                    top_k_stats[
                        "isolated_nodes"
                    ],

                "top_k_edges":
                    top_k_stats[
                        "non_zero_edges"
                    ],

                "top_k_negative_edges":
                    top_k_stats[
                        "negative_edges"
                    ],
            }
        )

    comparison = pd.DataFrame(
        records
    )

    return comparison

if __name__ == "__main__":

    from pathlib import Path

    from src.graph.temporal_graph import (
        build_return_matrix,
        load_clean_features,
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

    data = load_clean_features(
        DATA_FILE
    )

    returns = build_return_matrix(
        data
    )

    # =====================================================
    # LATEST GRAPH COMPARISON
    # =====================================================

    latest_date = returns.index[-1]

    correlation = rolling_correlation(
        returns=returns,
        date=latest_date,
        window=DEFAULT_WINDOW,
    )

    threshold_graph = (
        build_threshold_graph(
            correlation=correlation,
            threshold=DEFAULT_THRESHOLD,
        )
    )

    top_k_graph = build_top_k_graph(
        correlation=correlation,
        top_k=DEFAULT_TOP_K,
    )

    threshold_stats = graph_statistics(
        threshold_graph
    )

    top_k_stats = graph_statistics(
        top_k_graph
    )

    print("\n")
    print("=" * 90)
    print("LATEST GRAPH COMPARISON")
    print("=" * 90)

    print(
        f"Date: {latest_date}"
    )

    print("-" * 90)

    print("THRESHOLD GRAPH")

    print(
        f"Edges: "
        f"{threshold_stats['non_zero_edges']}"
    )

    print(
        f"Density: "
        f"{threshold_stats['density']:.3f}"
    )

    print(
        f"Minimum degree: "
        f"{threshold_stats['minimum_degree']}"
    )

    print(
        f"Isolated nodes: "
        f"{threshold_stats['isolated_nodes']}"
    )

    print("-" * 90)

    print("TOP-K GRAPH")

    print(
        f"Top-k: {DEFAULT_TOP_K}"
    )

    print(
        f"Edges: "
        f"{top_k_stats['non_zero_edges']}"
    )

    print(
        f"Density: "
        f"{top_k_stats['density']:.3f}"
    )

    print(
        f"Minimum degree: "
        f"{top_k_stats['minimum_degree']}"
    )

    print(
        f"Isolated nodes: "
        f"{top_k_stats['isolated_nodes']}"
    )

    # =====================================================
    # HISTORICAL COMPARISON
    # =====================================================

    comparison = compare_historical_graphs(
        returns=returns,
        window=DEFAULT_WINDOW,
        threshold=DEFAULT_THRESHOLD,
        top_k=DEFAULT_TOP_K,
    )

    print("\n")
    print("=" * 90)
    print("HISTORICAL GRAPH COMPARISON")
    print("=" * 90)

    print(
        f"Graphs evaluated: "
        f"{len(comparison)}"
    )

    print("-" * 90)

    print(
        f"Threshold average density: "
        f"{comparison['threshold_density'].mean():.3f}"
    )

    print(
        f"Top-k average density: "
        f"{comparison['top_k_density'].mean():.3f}"
    )

    print("-" * 90)

    print(
        f"Threshold dates with isolated nodes: "
        f"{int((comparison['threshold_isolated'] > 0).sum())}"
    )

    print(
        f"Top-k dates with isolated nodes: "
        f"{int((comparison['top_k_isolated'] > 0).sum())}"
    )

    print("-" * 90)

    print(
        f"Threshold minimum density: "
        f"{comparison['threshold_density'].min():.3f}"
    )

    print(
        f"Top-k minimum density: "
        f"{comparison['top_k_density'].min():.3f}"
    )

    print("-" * 90)

    print(
        f"Threshold average edges: "
        f"{comparison['threshold_edges'].mean():.2f}"
    )

    print(
        f"Top-k average edges: "
        f"{comparison['top_k_edges'].mean():.2f}"
    )

    print("-" * 90)

    print(
        f"Top-k dates with negative edges: "
        f"{int((comparison['top_k_negative_edges'] > 0).sum())}"
    )

    print("=" * 90)