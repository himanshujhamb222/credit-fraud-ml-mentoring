"""Lesson 1: The big picture — layman intuition to task roadmap."""

from __future__ import annotations

import streamlit as st

from st_compat import dataframe, mermaid_chart, metric
from volatility_lab.data import JUDGMENT_CALLS_DF, NOVICE_VS_EXPERT_DF, compute_oos_summary
from volatility_lessons.charts import sp500_regimes_chart
from volatility_lessons.ui import get_oos_data, get_sp500_data, lesson_header


def render() -> None:
    lesson_header(
        "1. The big picture (layman to task map)",
        "Volatility is tomorrow's market weather forecast: calm sunny weeks vs sudden April storms.",
        stage_badge=":green-badge[Stage 1 — Layman overview]",
        takeaways=[
            "Forecast tomorrow's S&P 500 risk, not tomorrow's price direction.",
            "Compare symmetric GARCH(1,1) against asymmetric GJR-GARCH(1,1,1).",
            "Score strictly unseen days with QLIKE and MSE.",
        ],
    )

    sp500 = get_sp500_data()
    oos = get_oos_data()
    stats = compute_oos_summary(oos)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric("Daily returns", f"{len(sp500) - 1}", help="2024-01-03 to 2025-12-09")
    with m2:
        metric("Unseen OOS days", f"{stats['n_days']}", help="After 250-day trailing window")
    with m3:
        metric("MLE convergence", f"{stats['gjr_conv_pct']:.0f}%", help="Both models converged every day")
    with m4:
        metric(
            "GJR QLIKE edge",
            f"-{stats['qlike_improv_pct']:.1f}%",
            delta=f"Wins {stats['gjr_win_rate_pct']:.1f}% of days",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown(":material/cloud: **Plain-English intuition**")
            st.markdown(
                """
- **Return:** did the market go up or down today?
- **Volatility:** how wildly could it swing tomorrow?
- **Clustering:** choppy days bunch into storms; calm days stay calm.
- **Leverage:** crashes scare investors more than rallies calm them.
"""
            )
    with col_b:
        with st.container(border=True):
            st.markdown(":material/target: **The assignment goal**")
            st.markdown(
                """
- **Input:** 487 S&P 500 trading days (`2024-2025`).
- **Models:** GARCH(1,1) benchmark vs GJR-GARCH(1,1,1).
- **Rule:** strict 250-day trailing window (zero leakage).
- **Output:** validated CSV ready for VaR and vol-targeting.
"""
            )

    st.markdown("**3-phase workflow (`task document_v2.txt`)**")
    mermaid_chart(
        """
flowchart LR
    Raw["sp500_ohlcv_2024_2025.csv"] --> P1["Phase 1: Validate & % Returns"]
    P1 --> P2["Phase 2: 250d Rolling GARCH vs GJR"]
    P2 --> P3["Phase 3: OOS QLIKE & MSE"]
    P3 --> Out["volatility_forecasts_evaluation.csv"]
    Out --> Chain["VaR & Vol-Targeted Trading"]
"""
    )

    sp500_regimes_chart(sp500)

    tab_calls, tab_novice = st.tabs(["3 core judgment calls", "Novice vs expert"])
    with tab_calls:
        st.markdown("Three econometric choices separate a clean forecast from a misleading one.")
        dataframe(JUDGMENT_CALLS_DF, hide_index=True)
    with tab_novice:
        st.markdown("Avoid four classic traps when forecasting financial volatility.")
        dataframe(NOVICE_VS_EXPERT_DF, hide_index=True)
