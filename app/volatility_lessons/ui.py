"""Shared compact UI helpers and cached data loaders for the Volatility Forecasting lab."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from volatility_lab.data import load_oos_evaluation, load_sp500_returns
from volatility_lab.interview_bank import VolatilityQA

_QTYPE_BADGE = {
    "Conceptual": ":blue-badge[Conceptual]",
    "Mathematical": ":violet-badge[Mathematical]",
    "Numerical": ":orange-badge[Numerical]",
    "Scenario": ":green-badge[Scenario]",
}


@st.cache_data(ttl=3600, max_entries=4)
def get_sp500_data() -> pd.DataFrame:
    """Cached S&P 500 daily OHLCV and percentage returns (2024-2025)."""
    return load_sp500_returns()


@st.cache_data(ttl=3600, max_entries=4)
def get_oos_data() -> pd.DataFrame:
    """Cached 236-day OOS forecast evaluation table."""
    return load_oos_evaluation()


def lesson_header(
    title: str,
    subtitle: str,
    *,
    stage_badge: str,
    takeaways: list[str] | None = None,
) -> None:
    """Compact lesson header: stage badge, title, 1-line subtitle, and crisp focus bullets."""
    st.markdown(stage_badge)
    st.header(title)
    st.caption(subtitle)
    if takeaways:
        with st.container(border=True):
            st.markdown(":material/school: **Key focus**")
            st.markdown("\n".join(f"- {item}" for item in takeaways))


def working(lines: list[str]) -> None:
    """Compact monospaced arithmetic block (3-5 lines)."""
    st.code("\n".join(lines), language="text")


def render_interview_qa(
    qas: list[VolatilityQA],
    *,
    key_prefix: str,
    heading: str = "Interview prep",
) -> None:
    """Render short, scannable interview Q&A cards."""
    st.subheader(heading)
    reveal_all = st.toggle("Reveal all answers", value=False, key=f"{key_prefix}_reveal_all")
    for qa in qas:
        badge = _QTYPE_BADGE.get(qa.q_type, f":gray-badge[{qa.q_type}]")
        with st.expander(f"{badge}  {qa.question}", expanded=reveal_all):
            st.markdown(qa.answer)
            st.info(f"**Takeaway:** {qa.key_point}", icon=":material/lightbulb:")
