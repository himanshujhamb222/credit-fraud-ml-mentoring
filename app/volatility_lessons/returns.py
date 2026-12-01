"""Lesson 2: Data hygiene & percentage returns — crisp, equation-first."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from st_compat import choice, dataframe, metric
from volatility_lab.interview_bank import CORE_QA_BY_TOPIC
from volatility_lab.models import scaling_diagnostics
from volatility_lessons.charts import returns_histogram_chart
from volatility_lessons.ui import get_sp500_data, lesson_header, render_interview_qa, working


def render() -> None:
    lesson_header(
        "2. Data hygiene & percentage returns",
        "Convert trending index prices into clean, 100x-scaled shocks without breaking the trading calendar.",
        stage_badge=":blue-badge[Stage 2 — Data preparation]",
        takeaways=[
            "Sort chronologically, deduplicate dates, keep genuine holiday gaps.",
            "Scale returns by 100x so MLE variance sits near O(1).",
            "Use squared return r_t^2 as the daily variance proxy.",
        ],
    )

    sp500 = get_sp500_data()

    tab_math, tab_demo, tab_code, tab_qa = st.tabs(
        ["Intuition & math", "Interactive demo", "Code & limits", "Interview prep"]
    )

    with tab_math:
        st.markdown("**Layman intuition:** A $50 move means little without price level; a `%` move compares any year fairly.")
        st.latex(
            r"r_t = 100 \times \frac{P_t - P_{t-1}}{P_{t-1}}, \qquad "
            r"RV_t = r_t^2, \qquad "
            r"\hat{\sigma}_{\text{ann},t} = \sqrt{252 \cdot \hat{\sigma}_t^2}"
        )
        with st.container(border=True):
            st.markdown(
                r"""
- **$r_t$:** daily percentage return (`-5.97` means `-5.97%` drop)
- **$RV_t = r_t^2$:** noisy daily realized variance proxy
- **$\sqrt{252}$:** scales 1-day std into annual `%` volatility
"""
            )

    with tab_demo:
        st.markdown("**Why scale by 100x?** Compare raw decimal returns vs percentage returns on S&P 500.")
        mode = choice(
            "Return scale",
            options=["Percentage (100 * r_t)", "Raw decimal (r_t)"],
            default="Percentage (100 * r_t)",
            key="ret_scale_mode",
            horizontal=True,
        )
        as_pct = mode.startswith("Percentage")

        dataframe(scaling_diagnostics(sp500["Ret_Pct"]), hide_index=True)
        returns_histogram_chart(sp500, as_percent=as_pct)

        # Worked arithmetic on the real April 4, 2025 sell-off
        p_prev, p_curr = 5396.52, 5074.08
        r_pct = 100.0 * (p_curr - p_prev) / p_prev
        rv_val = r_pct**2
        ann_vol = (rv_val * 252.0) ** 0.5

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric("Valid returns", f"{len(sp500) - 1}")
        with c2:
            metric("Holiday gaps (>=4d)", f"{int((sp500['Gap_Days'] >= 4).sum())}")
        with c3:
            metric("2025-04-04 return", f"{r_pct:.2f}%")
        with c4:
            metric("Squared proxy r_t^2", f"{rv_val:.2f}")

        working(
            [
                f"2025-04-03 Close = {p_prev:.2f}  ->  2025-04-04 Close = {p_curr:.2f}",
                f"r_t  = 100 * ({p_curr:.2f} - {p_prev:.2f}) / {p_prev:.2f} = {r_pct:.3f}%",
                f"RV_t = r_t^2 = ({r_pct:.3f})^2 = {rv_val:.2f}  (daily variance units)",
                f"Single-day annualized magnitude = sqrt(252 * {rv_val:.2f}) = {ann_vol:.1f}%",
            ]
        )

    with tab_code:
        st.code(
            """import pandas as pd

df = (
    pd.read_csv("sp500_ohlcv_2024_2025.csv", parse_dates=["Date"])
    .sort_values("Date")
    .drop_duplicates("Date")
    .dropna(subset=["Close"])
)
ret = df.assign(Ret_Pct=df["Close"].pct_change() * 100).dropna(subset=["Ret_Pct"])
""",
            language="python",
        )
        pitfalls = pd.DataFrame(
            [
                {"Pitfall": "Forward-filling holidays", "Fix": "Keep genuine calendar gaps; never invent 0% days"},
                {"Pitfall": "Unscaled decimal returns", "Fix": "Multiply by 100 so MLE gradients stay well-scaled"},
                {"Pitfall": "Unsorted / duplicate dates", "Fix": "Sort ascending + drop_duplicates before pct_change"},
                {"Pitfall": "Modifying source CSV", "Fix": "Keep sp500_ohlcv_2024_2025.csv strictly read-only"},
            ]
        )
        dataframe(pitfalls, hide_index=True)

    with tab_qa:
        render_interview_qa(CORE_QA_BY_TOPIC["Returns"], key_prefix="qa_returns")
