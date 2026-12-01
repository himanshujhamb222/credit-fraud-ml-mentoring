"""Adaptive Volatility Forecasting (GARCH vs GJR-GARCH) teaching lab."""

from __future__ import annotations

import streamlit as st

from st_compat import button
from volatility_lessons import (
    evaluation,
    garch,
    gjr_garch,
    mastery,
    overview,
    returns,
    rolling,
)

STEPS = [
    "1. Big picture (Layman)",
    "2. Returns & data hygiene",
    "3. GARCH(1,1) baseline",
    "4. GJR-GARCH(1,1,1) asymmetry",
    "5. Rolling 250-day window",
    "6. QLIKE vs MSE & S&P 500 verdict",
    "7. Risk chain & interview mastery",
]

STEP_RENDERERS = {
    STEPS[0]: overview.render,
    STEPS[1]: returns.render,
    STEPS[2]: garch.render,
    STEPS[3]: gjr_garch.render,
    STEPS[4]: rolling.render,
    STEPS[5]: evaluation.render,
    STEPS[6]: mastery.render,
}


def _shift_step(delta: int) -> None:
    current = st.session_state.get("vol_step_radio", STEPS[0])
    idx = STEPS.index(current) if current in STEPS else 0
    st.session_state.vol_step_radio = STEPS[max(0, min(len(STEPS) - 1, idx + delta))]


def render() -> None:
    if st.session_state.get("vol_step_radio") not in STEPS:
        st.session_state.vol_step_radio = STEPS[0]

    st.title("Adaptive volatility forecasting lab")
    st.caption(
        "Layman-to-technical walkthrough of S&P 500 (2024-2025) GARCH(1,1) vs GJR-GARCH(1,1,1): "
        "equations, interactive demos, rolling anti-leakage validation, and QLIKE vs MSE."
    )

    st.sidebar.caption("Volatility forecasting path")
    current = st.sidebar.radio(
        "Topic",
        options=STEPS,
        index=0,
        key="vol_step_radio",
    )
    idx = STEPS.index(current) if current in STEPS else 0

    prev_col, _, next_col = st.columns([1, 4, 1])
    with prev_col:
        button(
            "Previous",
            key="vol_prev",
            disabled=idx == 0,
            on_click=_shift_step,
            args=(-1,),
        )
    with next_col:
        button(
            "Next",
            key="vol_next",
            disabled=idx == len(STEPS) - 1,
            on_click=_shift_step,
            args=(1,),
        )

    st.markdown(f"**{current}** · section {idx + 1} of {len(STEPS)}")
    STEP_RENDERERS[current]()
