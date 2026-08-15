"""
=========================================================
Temporal Graph Sector Rotation Network (TGSRN)

Dynamic Signed Sector Graph

Constructs rolling correlation-based graphs where:
- Nodes = NSE sector indices
- Edges = rolling Pearson correlations
- Edge weights retain their sign
- Graphs evolve through time

Author: Nischal Singh
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

DEFAULT_WINDOW = 60

DEFAULT_THRESHOLD = 0.30


# =========================================================
# LOAD CLEAN DATA
# =========================================================

def load_clean_features(
    file_path: Path,
) -> pd.DataFrame:
    """
    Load the model-ready feature dataset.
    """

    data = pd.read_csv(
        file_path,
        index_col="Date",
        parse_dates=True,
    )

    data.index.name = "Date"

    return data.sort_index()


# =========================================================
# BUILD RETURN MATRIX
# =========================================================

def build_return_matrix(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a Date × Sector return matrix.

    The model-ready dataset does not retain the raw
    sector_return column, so returns are reconstructed
    from sector_close.

    This keeps graph construction independent from the
    feature-cleaning selection.
    """

    required_columns = {
        "sector_close",
        "sector",
    }

    missing_columns = (
        required_columns
        - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    prices = (
        data.reset_index()
        .pivot(
            index="Date",
            columns="sector",
            values="sector_close",
        )
        .sort_index()
    )

    returns = prices.pct_change()

    return returns


# =========================================================
# CALCULATE ROLLING CORRELATION
# =========================================================

def calculate_rolling_correlation(
    returns: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """
    Calculate rolling Pearson correlation matrices.

    Each matrix uses only observations available up to
    that date.
    """

    correlation_matrices = {}

    rolling = returns.rolling(
        window=window,
        min_periods=window,
    )

    for date, window_data in rolling:

        if len(window_data) < window:
            continue

        correlation = (
            window_data.corr()
        )

        correlation_matrices[date] = (
            correlation
        )

    return correlation_matrices


# =========================================================
# APPLY EDGE THRESHOLD
# =========================================================

def apply_edge_threshold(
    correlation: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """
    Convert a correlation matrix into a signed adjacency
    matrix.

    Correlations with absolute value below the threshold
    are removed.

    Diagonal self-connections are removed.
    """

    adjacency = correlation.copy()

    adjacency = adjacency.where(
    adjacency.abs() >= threshold,
    0.0,
)

# Make an explicitly writable NumPy copy.
    matrix = adjacency.to_numpy(
    dtype=float,
    copy=True,
)

    np.fill_diagonal(
    matrix,
    0.0,
)

    adjacency = pd.DataFrame(
    matrix,
    index=correlation.index,
    columns=correlation.columns,
)

    return adjacency


# =========================================================
# GRAPH STATISTICS
# =========================================================

def graph_statistics(
    adjacency: pd.DataFrame,
) -> dict:
    """
    Calculate basic graph diagnostics.
    """

    matrix = adjacency.to_numpy()

    # Exclude diagonal
    non_zero_edges = (
        np.count_nonzero(matrix)
    )

    possible_edges = (
        matrix.shape[0]
        * (matrix.shape[0] - 1)
    )

    density = (
        non_zero_edges / possible_edges
        if possible_edges > 0
        else 0.0
    )

    positive_edges = int(
        np.sum(matrix > 0)
    )

    negative_edges = int(
        np.sum(matrix < 0)
    )

    return {
        "nodes": matrix.shape[0],
        "non_zero_edges": non_zero_edges,
        "positive_edges": positive_edges,
        "negative_edges": negative_edges,
        "density": density,
    }


# =========================================================
# BUILD SINGLE GRAPH
# =========================================================

def build_graph(
    returns: pd.DataFrame,
    date: pd.Timestamp,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    """
    Build one dynamic signed graph for a given date.
    """

    if date not in returns.index:
        raise ValueError(
            f"Date not found: {date}"
        )

    end_position = returns.index.get_loc(
        date
    )

    if isinstance(end_position, slice):
        end_position = end_position.stop - 1

    start_position = (
        end_position - window + 1
    )

    if start_position < 0:
        raise ValueError(
            f"Insufficient history for {date}. "
            f"Need {window} observations."
        )

    window_data = returns.iloc[
        start_position:
        end_position + 1
    ]

    correlation = (
        window_data.corr()
    )

    adjacency = apply_edge_threshold(
        correlation=correlation,
        threshold=threshold,
    )

    statistics = graph_statistics(
        adjacency
    )

    return adjacency, statistics


# =========================================================
# BUILD TEMPORAL GRAPH SEQUENCE
# =========================================================

def build_temporal_graphs(
    returns: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """
    Build a sequence of rolling signed graphs.
    """

    graphs = {}

    valid_dates = returns.index[
        window - 1:
    ]

    for date in valid_dates:

        adjacency, _ = build_graph(
            returns=returns,
            date=date,
            window=window,
            threshold=threshold,
        )

        graphs[date] = adjacency

    return graphs


# =========================================================
# MAIN TEST
# =========================================================

def validate_temporal_graphs(
    returns: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """
    Validate the statistical properties of the complete
    rolling graph sequence.
    """

    records = []

    graphs = build_temporal_graphs(
        returns=returns,
        window=window,
        threshold=threshold,
    )

    for date, adjacency in graphs.items():

        stats = graph_statistics(
            adjacency
        )

        records.append(
            {
                "Date": date,
                "nodes": stats["nodes"],
                "non_zero_edges": stats[
                    "non_zero_edges"
                ],
                "positive_edges": stats[
                    "positive_edges"
                ],
                "negative_edges": stats[
                    "negative_edges"
                ],
                "density": stats[
                    "density"
                ],
            }
        )

    validation = pd.DataFrame(
        records
    )

    if not validation.empty:

        validation = (
            validation
            .sort_values("Date")
            .reset_index(drop=True)
        )

    return validation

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

    data = load_clean_features(
        DATA_FILE
    )

    print(
        f"Rows: {len(data)}"
    )

    print(
        f"Sectors: {data['sector'].nunique()}"
    )

    print(
        f"Date range: "
        f"{data.index.min()} → "
        f"{data.index.max()}"
    )

    # =====================================================
    # BUILD RETURN MATRIX
    # =====================================================

    returns = build_return_matrix(
        data
    )

    print("\n")
    print("=" * 90)
    print("SECTOR RETURN MATRIX")
    print("=" * 90)

    print(
        f"Rows: {len(returns)}"
    )

    print(
        f"Columns: {len(returns.columns)}"
    )

    print(
        returns.tail().to_string()
    )

    # =====================================================
    # TEST LATEST GRAPH
    # =====================================================

    latest_date = returns.index[-1]

    adjacency, statistics = build_graph(
        returns=returns,
        date=latest_date,
        window=DEFAULT_WINDOW,
        threshold=DEFAULT_THRESHOLD,
    )

    print("\n")
    print("=" * 90)
    print("LATEST DYNAMIC SIGNED GRAPH")
    print("=" * 90)

    print(
        f"Date: {latest_date}"
    )

    print(
        f"Rolling window: "
        f"{DEFAULT_WINDOW} trading days"
    )

    print(
        f"Edge threshold: "
        f"|correlation| >= "
        f"{DEFAULT_THRESHOLD}"
    )

    print("-" * 90)

    print(
        adjacency.round(3).to_string()
    )

    print("-" * 90)

    print(
        f"Nodes: "
        f"{statistics['nodes']}"
    )

    print(
        f"Non-zero edges: "
        f"{statistics['non_zero_edges']}"
    )

    print(
        f"Positive edges: "
        f"{statistics['positive_edges']}"
    )

    print(
        f"Negative edges: "
        f"{statistics['negative_edges']}"
    )

    print(
        f"Graph density: "
        f"{statistics['density']:.3f}"
    )

    # =====================================================
    # TEMPORAL GRAPH VALIDATION
    # =====================================================

    validation = validate_temporal_graphs(
        returns=returns,
        window=DEFAULT_WINDOW,
        threshold=DEFAULT_THRESHOLD,
    )

    print("\n")
    print("=" * 90)
    print("TEMPORAL GRAPH VALIDATION")
    print("=" * 90)

    print(
        f"Graphs generated: "
        f"{len(validation)}"
    )

    print(
        f"Average density: "
        f"{validation['density'].mean():.3f}"
    )

    print(
        f"Minimum density: "
        f"{validation['density'].min():.3f}"
    )

    print(
        f"Maximum density: "
        f"{validation['density'].max():.3f}"
    )

    print(
        f"Total positive edges observed: "
        f"{int(validation['positive_edges'].sum())}"
    )

    print(
        f"Total negative edges observed: "
        f"{int(validation['negative_edges'].sum())}"
    )

    print(
        f"Dates containing negative edges: "
        f"{int((validation['negative_edges'] > 0).sum())}"
    )

    print("-" * 90)

    print("First 5 graph statistics:")

    print(
        validation.head().to_string(
            index=False
        )
    )

    print("-" * 90)

    print("Last 5 graph statistics:")

    print(
        validation.tail().to_string(
            index=False
        )
    )

    print("=" * 90)