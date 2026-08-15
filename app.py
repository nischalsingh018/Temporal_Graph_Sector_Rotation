import streamlit as st
import pandas as pd
from pathlib import Path


# ============================================================
# TGSRN - PROFESSIONAL RESEARCH DASHBOARD
# ============================================================

st.set_page_config(
    page_title="TGSRN | Quantitative Research Dashboard",
    page_icon="TGSRN",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


# ============================================================
# PROFESSIONAL UI STYLE
# ============================================================

st.markdown(
    """
    <style>

    /* Main content */

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    .tg-title {
        font-size: 2.65rem;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 0.15rem;
    }

    .tg-subtitle {
        font-size: 1.05rem;
        color: #6b7280;
        margin-bottom: 1.2rem;
    }

    /* Status badges */

    .status-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 0.5rem 0 1.5rem 0;
    }

    .status-badge {
        padding: 6px 12px;
        border-radius: 18px;
        border: 1px solid #d1d5db;
        background: #f8fafc;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.2px;
    }

    /* Research box */

    .research-box {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        background: #f8fafc;
        margin-bottom: 1.4rem;
    }

    /* Metric cards */

    div[data-testid="stMetric"] {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 15px 16px;
        background: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        font-weight: 650;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 750;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {
        border-right: 1px solid #e5e7eb;
    }

    /* Section title */

    .section-title {
        font-size: 1.35rem;
        font-weight: 750;
        margin-top: 1rem;
        margin-bottom: 0.7rem;
    }

    /* Disclaimer */

    .disclaimer {
        border-left: 4px solid #6b7280;
        border-radius: 4px;
        background: #f8fafc;
        padding: 0.9rem 1rem;
        color: #4b5563;
        font-size: 0.86rem;
        margin-top: 1.5rem;
    }

    /* Footer */

    .footer {
        text-align: center;
        color: #6b7280;
        font-size: 0.78rem;
        padding: 1.5rem 0 0.5rem 0;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_csv(filename):
    path = MODELS / filename

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


performance = load_csv("step34_performance_metrics.csv")
equity = load_csv("step34_equity_curve.csv")
sector = load_csv("step34_sector_contribution.csv")
yearly = load_csv("step34_yearly_performance.csv")
benchmarks = load_csv("step32_benchmark_results.csv")
robustness = load_csv("step33_robustness_results.csv")
comparison = load_csv("step31_model_comparison.csv")


# ============================================================
# PERFORMANCE VALUES
# ============================================================

def get_metric(column, default):
    if performance is None or performance.empty:
        return default

    if column not in performance.columns:
        return default

    value = performance.iloc[0][column]

    if pd.isna(value):
        return default

    return float(value)


initial_capital = get_metric("Initial Capital", 100000.0)
final_capital = get_metric("Final Capital", 120882.75)
total_return = get_metric("Total Return", 0.2088)
cagr = get_metric("CAGR", 0.1297)
volatility = get_metric("Annualized Volatility", 0.0810)
sharpe = get_metric("Sharpe Ratio", 1.574)
sortino = get_metric("Sortino Ratio", 2.906)
max_drawdown = get_metric("Maximum Drawdown", -0.0481)
calmar = get_metric("Calmar Ratio", 2.696)
win_rate = get_metric("Win Rate", 0.5714)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.6px;
        margin-bottom: 0.05rem;
    ">
        TGSRN
    </div>

    <div style="
        font-size: 0.80rem;
        color: #6b7280;
        margin-bottom: 1.3rem;
    ">
        Temporal Graph Sector Rotation Network
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Research Modules",
    [
        "Overview",
        "Performance",
        "Benchmarks",
        "Sector Analysis",
        "Robustness",
        "Methodology",
        "Research Figures",
    ],
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    **Strategy Configuration**

    **Universe:** 9 sector indices

    **Features:** 19 / sector

    **Forecast horizon:** 5 trading days

    **Portfolio:** Top 3 sectors

    **Weighting:** Equal weight

    **Rebalance:** 5 trading days

    **Evaluation:** Out-of-sample
    """
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Historical quantitative research only. "
    "Not investment advice."
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="tg-title">
        TGSRN - Temporal Graph Sector Rotation Network
    </div>

    <div class="tg-subtitle">
        Graph-based quantitative research dashboard for Indian equity
        sector rotation
    </div>

    <div class="status-row">
        <span class="status-badge">OUT-OF-SAMPLE RESEARCH</span>
        <span class="status-badge">9 SECTORS</span>
        <span class="status-badge">19 FEATURES</span>
        <span class="status-badge">5-DAY HORIZON</span>
        <span class="status-badge">TOP-3 PORTFOLIO</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        """
        <div class="research-box">
            <strong>Research Summary</strong><br><br>

            TGSRN represents Indian equity sectors as nodes in a dynamic
            graph, combines sector-level market features with temporal
            relationships, forecasts 5-trading-day sector returns, and
            ranks sectors cross-sectionally for systematic portfolio
            construction.
            <br><br>

            The dashboard presents validated out-of-sample backtest
            results, benchmark comparisons, sector contribution analysis,
            risk analytics, and robustness testing.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">Key Research Results</div>',
        unsafe_allow_html=True,
    )

    row1 = st.columns(5)

    row1[0].metric(
        "Total Return",
        f"{total_return * 100:.2f}%",
    )

    row1[1].metric(
        "CAGR",
        f"{cagr * 100:.2f}%",
    )

    row1[2].metric(
        "Sharpe Ratio",
        f"{sharpe:.3f}",
    )

    row1[3].metric(
        "Sortino Ratio",
        f"{sortino:.3f}",
    )

    row1[4].metric(
        "Max Drawdown",
        f"{max_drawdown * 100:.2f}%",
    )

    st.markdown("")

    row2 = st.columns(5)

    row2[0].metric(
        "Initial Capital",
        f"INR {initial_capital:,.0f}",
    )

    row2[1].metric(
        "Final Capital",
        f"INR {final_capital:,.2f}",
    )

    row2[2].metric(
        "Annual Volatility",
        f"{volatility * 100:.2f}%",
    )

    row2[3].metric(
        "Calmar Ratio",
        f"{calmar:.3f}",
    )

    row2[4].metric(
        "Win Rate",
        f"{win_rate * 100:.2f}%",
    )

    st.markdown("---")

    if equity is not None and not equity.empty:

        equity_plot = equity.copy()

        if "Date" in equity_plot.columns:
            equity_plot["Date"] = pd.to_datetime(
                equity_plot["Date"]
            )

        if "capital_after" in equity_plot.columns:

            st.markdown(
                '<div class="section-title">Out-of-Sample Equity Curve</div>',
                unsafe_allow_html=True,
            )

            chart = equity_plot.set_index("Date")[
                ["capital_after"]
            ]

            st.line_chart(chart, use_container_width=True)

    # --------------------------------------------------------
    # QUICK COMPARISON
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">TGSRN vs Simple Benchmarks</div>',
        unsafe_allow_html=True,
    )

    if benchmarks is not None and not benchmarks.empty:

        if "Strategy" in benchmarks.columns:

            return_column = None

            for candidate in [
                "Total Return",
                "total_return",
                "Total Return (%)",
            ]:
                if candidate in benchmarks.columns:
                    return_column = candidate
                    break

            if return_column is not None:

                benchmark_chart = benchmarks.set_index(
                    "Strategy"
                )[[return_column]]

                st.bar_chart(
                    benchmark_chart,
                    use_container_width=True,
                )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            **Best simple benchmark**

            Trend / Price vs MA200

            **4.11% total return**
            """
        )

    with col2:

        st.markdown(
            """
            **TGSRN excess return**

            **+16.77 percentage points**

            versus the best simple benchmark
            """
        )


# ============================================================
# PERFORMANCE
# ============================================================

elif page == "Performance":

    st.subheader("Performance & Risk Analytics")

    cols = st.columns(5)

    cols[0].metric(
        "Total Return",
        f"{total_return * 100:.2f}%",
    )

    cols[1].metric(
        "CAGR",
        f"{cagr * 100:.2f}%",
    )

    cols[2].metric(
        "Volatility",
        f"{volatility * 100:.2f}%",
    )

    cols[3].metric(
        "Sharpe",
        f"{sharpe:.3f}",
    )

    cols[4].metric(
        "Drawdown",
        f"{max_drawdown * 100:.2f}%",
    )

    st.markdown("---")

    if equity is not None and not equity.empty:

        equity_plot = equity.copy()

        if "Date" in equity_plot.columns:
            equity_plot["Date"] = pd.to_datetime(
                equity_plot["Date"]
            )

        st.markdown(
            '<div class="section-title">Equity Curve</div>',
            unsafe_allow_html=True,
        )

        if "capital_after" in equity_plot.columns:

            st.line_chart(
                equity_plot.set_index("Date")[
                    ["capital_after"]
                ],
                use_container_width=True,
            )

        st.markdown(
            '<div class="section-title">Drawdown</div>',
            unsafe_allow_html=True,
        )

        if "drawdown" in equity_plot.columns:

            st.line_chart(
                equity_plot.set_index("Date")[
                    ["drawdown"]
                ],
                use_container_width=True,
            )

    st.markdown(
        '<div class="section-title">Performance Metrics</div>',
        unsafe_allow_html=True,
    )

    if performance is not None:

        metrics_table = performance.T.reset_index()

        metrics_table.columns = [
            "Metric",
            "Value",
        ]

        st.dataframe(
            metrics_table,
            use_container_width=True,
            hide_index=True,
        )

    st.markdown(
        '<div class="section-title">Yearly Performance</div>',
        unsafe_allow_html=True,
    )

    if yearly is not None:

        st.dataframe(
            yearly,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# BENCHMARKS
# ============================================================

elif page == "Benchmarks":

    st.subheader("Benchmark Comparison")

    st.markdown(
        """
        TGSRN is evaluated against simple technical-ranking strategies
        using the same research framework and out-of-sample period.
        """
    )

    if benchmarks is not None and not benchmarks.empty:

        st.dataframe(
            benchmarks,
            use_container_width=True,
            hide_index=True,
        )

        return_column = None

        for candidate in [
            "Total Return",
            "total_return",
            "Total Return (%)",
        ]:
            if candidate in benchmarks.columns:
                return_column = candidate
                break

        if return_column is not None:

            st.markdown(
                '<div class="section-title">Total Return Comparison</div>',
                unsafe_allow_html=True,
            )

            chart = benchmarks.set_index(
                "Strategy"
            )[[return_column]]

            st.bar_chart(
                chart,
                use_container_width=True,
            )

    st.markdown("---")

    cols = st.columns(3)

    cols[0].metric(
        "TGSRN Return",
        "20.88%",
    )

    cols[1].metric(
        "Best Simple Benchmark",
        "4.11%",
    )

    cols[2].metric(
        "Excess Return",
        "+16.77 pp",
    )

    st.info(
        "The best simple benchmark was Trend / Price vs MA200. "
        "TGSRN returned 20.88% versus 4.11%."
    )


# ============================================================
# SECTOR ANALYSIS
# ============================================================

elif page == "Sector Analysis":

    st.subheader("Sector Contribution Analysis")

    if sector is None or sector.empty:

        st.warning(
            "Sector contribution data could not be loaded."
        )

    else:

        st.dataframe(
            sector,
            use_container_width=True,
            hide_index=True,
        )

        if (
            "sector" in sector.columns
            and "total_contribution" in sector.columns
        ):

            st.markdown(
                '<div class="section-title">Total Contribution</div>',
                unsafe_allow_html=True,
            )

            contribution = (
                sector
                .set_index("sector")[
                    ["total_contribution"]
                ]
                .sort_values(
                    "total_contribution",
                    ascending=True,
                )
            )

            st.bar_chart(
                contribution,
                use_container_width=True,
            )

            top_sector = sector.loc[
                sector["total_contribution"].idxmax()
            ]

            bottom_sector = sector.loc[
                sector["total_contribution"].idxmin()
            ]

            cols = st.columns(2)

            cols[0].metric(
                "Top Contributor",
                str(top_sector["sector"]),
            )

            cols[1].metric(
                "Lowest Contributor",
                str(bottom_sector["sector"]),
            )


# ============================================================
# ROBUSTNESS
# ============================================================

elif page == "Robustness":

    st.subheader("Robustness Analysis")

    st.markdown(
        """
        Robustness testing evaluates TGSRN across different portfolio
        sizes and rebalance frequencies.
        """
    )

    if robustness is None or robustness.empty:

        st.warning(
            "Robustness data could not be loaded."
        )

    else:

        st.dataframe(
            robustness,
            use_container_width=True,
            hide_index=True,
        )

        if "strategy" in robustness.columns:

            tgsrn = robustness[
                robustness["strategy"]
                .astype(str)
                .str.upper()
                .eq("TGSRN")
            ].copy()

            if not tgsrn.empty:

                positive = (
                    tgsrn["total_return"] > 0
                ).sum()

                total = len(tgsrn)

                median_return = (
                    tgsrn["total_return"]
                    .median()
                )

                st.markdown("---")

                cols = st.columns(3)

                cols[0].metric(
                    "TGSRN Configurations",
                    str(total),
                )

                cols[1].metric(
                    "Positive Configurations",
                    f"{positive} / {total}",
                )

                cols[2].metric(
                    "Positive Ratio",
                    f"{positive / total * 100:.2f}%",
                )

                st.metric(
                    "Median Robustness Return",
                    f"{median_return * 100:.2f}%",
                )


# ============================================================
# METHODOLOGY
# ============================================================

elif page == "Methodology":

    st.subheader("TGSRN Research Methodology")

    st.markdown(
        """
        ## Research Objective

        The objective is to determine whether a temporal graph
        representation of Indian equity sectors can improve
        cross-sectional sector selection over simple technical-ranking
        approaches.

        ## Sector Universe

        The model contains nine sector indices:

        - NIFTY AUTO
        - NIFTY BANK
        - NIFTY FMCG
        - NIFTY IT
        - NIFTY MEDIA
        - NIFTY METAL
        - NIFTY PHARMA
        - NIFTY PSU BANK
        - NIFTY REALTY

        ## Feature Engineering

        The model uses 19 sector-level features covering:

        - Momentum
        - Relative strength
        - Trend
        - Volatility
        - Downside risk

        ## Dynamic Graph

        Each sector is represented as a graph node.

        Relationships between sector return series form the graph edges.

        The resulting representation is a sequence of dynamic sector
        graphs rather than independent sector time series.

        ## Forecasting

        The prediction horizon is:

        **5 trading days**

        Sector forecasts are ranked cross-sectionally.

        ## Portfolio Construction

        The final research strategy selects:

        **Top 3 predicted sectors**

        using:

        **Equal portfolio weights**

        with:

        **5-trading-day rebalancing**

        ## Chronological Evaluation

        Training:

        **2016-01-21 to 2023-05-22**

        Validation:

        **2023-05-23 to 2024-12-13**

        Test:

        **2024-12-16 to 2026-07-13**

        The temporal leakage check passed.

        ## Research Evaluation

        The research evaluates:

        - Out-of-sample performance
        - Benchmark performance
        - Risk-adjusted returns
        - Sector contribution
        - Portfolio robustness
        """
    )

    st.warning(
        "Historical backtest results do not guarantee future "
        "investment performance. This dashboard is for quantitative "
        "research and educational purposes only."
    )


# ============================================================
# RESEARCH FIGURES
# ============================================================

elif page == "Research Figures":

    st.subheader("Research Figures")

    figures = [
        (
            "Equity Curve",
            "01_tgsrn_equity_curve.png",
        ),
        (
            "Drawdown",
            "02_tgsrn_drawdown.png",
        ),
        (
            "TGSRN vs Benchmarks",
            "03_tgsrn_vs_benchmarks.png",
        ),
        (
            "Annual Performance",
            "04_tgsrn_annual_performance.png",
        ),
        (
            "Sector Contribution",
            "05_sector_contribution.png",
        ),
        (
            "Top-K Robustness",
            "07_topk_robustness.png",
        ),
    ]

    for title, filename in figures:

        image_path = FIGURES / filename

        if image_path.exists():

            st.markdown(
                f'<div class="section-title">{title}</div>',
                unsafe_allow_html=True,
            )

            st.image(
                str(image_path),
                use_container_width=True,
            )

        else:

            st.warning(
                f"Figure not found: {filename}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="disclaimer">
        <strong>Research Disclaimer:</strong>
        This dashboard presents historical backtest results for
        quantitative research and educational purposes. Historical
        performance does not guarantee future results. Nothing presented
        here constitutes investment advice or a recommendation to buy
        or sell securities.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="footer">
        TGSRN - Temporal Graph Sector Rotation Network
        <br>
        Quantitative Research Dashboard
    </div>
    """,
    unsafe_allow_html=True,
)