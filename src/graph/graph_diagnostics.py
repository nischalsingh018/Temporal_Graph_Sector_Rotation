"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Graph Diagnostics

Checks connectivity and structural quality of the
dynamic sector graphs before model training.

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONNECTED COMPONENTS
# =========================================================

def count_connected_components(
    adjacency: pd.DataFrame,
) -> int:
    """
    Count connected components using the undirected
    structure of the graph.

    Edge signs are ignored for connectivity.
    """

    matrix = adjacency.to_numpy(
        dtype=float,
        copy=True,
    )

    n_nodes = matrix.shape[0]

    visited = set()

    components = 0

    for start in range(n_nodes):

        if start in visited:
            continue

        components += 1

        stack = [start]

        while stack:

            node = stack.pop()

            if node in visited:
                continue

            visited.add(node)

            neighbors = np.where(
                matrix[node] != 0
            )[0]

            for neighbor in neighbors:

                if neighbor not in visited:
                    stack.append(
                        int(neighbor)
                    )

    return components


# =========================================================
# GRAPH DIAGNOSTICS
# =========================================================

def diagnose_graph(
    adjacency: pd.DataFrame,
) -> dict:
    """
    Calculate structural diagnostics for one graph.
    """

    matrix = adjacency.to_numpy(
        dtype=float,
        copy=True,
    )

    degrees = (
        np.count_nonzero(
            matrix,
            axis=1,
        )
    )

    isolated_nodes = int(
        np.sum(degrees == 0)
    )

    components = (
        count_connected_components(
            adjacency
        )
    )

    return {
        "nodes": int(len(degrees)),
        "minimum_degree": int(
            degrees.min()
        ),
        "maximum_degree": int(
            degrees.max()
        ),
        "average_degree": float(
            degrees.mean()
        ),
        "isolated_nodes": isolated_nodes,
        "connected_components": components,
    }


# =========================================================
# TEMPORAL DIAGNOSTICS
# =========================================================

def diagnose_temporal_graphs(
    returns: pd.DataFrame,
    window: int = 60,
    threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Diagnose every graph in the temporal graph sequence.

    Graph construction is imported from the validated
    temporal graph module.
    """

    from src.graph.temporal_graph import (
        build_temporal_graphs,
    )

    graphs = build_temporal_graphs(
        returns=returns,
        window=window,
        threshold=threshold,
    )

    records = []

    for date, adjacency in graphs.items():

        stats = diagnose_graph(
            adjacency
        )

        records.append(
            {
                "Date": date,
                **stats,
            }
        )

    diagnostics = pd.DataFrame(
        records
    )

    if not diagnostics.empty:

        diagnostics = (
            diagnostics
            .sort_values("Date")
            .reset_index(drop=True)
        )

    return diagnostics


# =========================================================
# MAIN TEST
# =========================================================

if __name__ == "__main__":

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

    print(
        f"Return observations: "
        f"{len(returns)}"
    )

    print(
        f"Sectors: "
        f"{len(returns.columns)}"
    )

    print("\n")
    print("=" * 90)
    print("TEMPORAL GRAPH STRUCTURAL DIAGNOSTICS")
    print("=" * 90)

    diagnostics = diagnose_temporal_graphs(
        returns=returns,
        window=60,
        threshold=0.30,
    )

    print(
        f"Graphs diagnosed: "
        f"{len(diagnostics)}"
    )

    print("-" * 90)

    print(
        f"Minimum node degree observed: "
        f"{diagnostics['minimum_degree'].min()}"
    )

    print(
        f"Maximum node degree observed: "
        f"{diagnostics['maximum_degree'].max()}"
    )

    print(
        f"Average node degree: "
        f"{diagnostics['average_degree'].mean():.3f}"
    )

    print(
        f"Total isolated-node observations: "
        f"{int(diagnostics['isolated_nodes'].sum())}"
    )

    print(
        f"Maximum connected components: "
        f"{diagnostics['connected_components'].max()}"
    )

    print(
        f"Dates with isolated nodes: "
        f"{int((diagnostics['isolated_nodes'] > 0).sum())}"
    )

    print(
        f"Dates with disconnected graphs: "
        f"{int((diagnostics['connected_components'] > 1).sum())}"
    )

    print("-" * 90)

    print("First 5 diagnostics:")

    print(
        diagnostics.head().to_string(
            index=False
        )
    )

    print("-" * 90)

    print("Last 5 diagnostics:")

    print(
        diagnostics.tail().to_string(
            index=False
        )
    )

    print("=" * 90)