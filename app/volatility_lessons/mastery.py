"""Lesson 7: Downstream risk chain, deliverables checklist, and interview mastery bank."""

from __future__ import annotations

import streamlit as st

from st_compat import choice, dataframe, metric
from volatility_lab.data import TASK_ARTIFACTS_DF
from volatility_lab.interview_bank import CROSS_TOPIC_SCENARIOS, all_volatility_questions
from volatility_lab.models import compute_var_and_vol_target
from volatility_lessons.ui import get_oos_data, lesson_header, render_interview_qa, working


def render() -> None:
    lesson_header(
        "7. Downstream risk chain & interview mastery",
        "Connect validated GJR-GARCH forecasts to Value-at-Risk, position sizing, and final deliverables.",
        stage_badge=":green-badge[Stage 7 — Production chain & mastery]",
        takeaways=[
            "GJR-GARCH(1,1,1) is selected for VaR and vol-targeted trading.",
            "Every forecast converts directly into 1-day risk budget and portfolio weight.",
            "Drill all 24 conceptual, math, numerical, and scenario questions below.",
        ],
    )

    oos = get_oos_data()

    tab_chain, tab_files, tab_bank = st.tabs(
        ["Downstream VaR & sizing", "Task deliverables", "Full interview bank"]
    )

    with tab_chain:
        st.markdown("**Why do quants forecast tomorrow's variance?** Plug $\\hat{\\sigma}_t$ straight into risk limits and position sizing.")
        st.latex(
            r"\text{VaR}_{95\%,t} = 1.645 \cdot \hat{\sigma}_t \cdot V, "
            r"\qquad\qquad "
            r"w_t = \min\!\left(w_{\max},\; \frac{\sigma_{\text{target}}}{\hat{\sigma}_{\text{ann},t}}\right)"
        )
        with st.container(border=True):
            st.markdown(
                r"""
- **$\text{VaR}_{95\%,t}$:** worst expected 1-day dollar loss on portfolio value $V$
- **$w_t$:** volatility-targeted weight shrinks automatically when April storms hit
- **Direct link:** lower QLIKE means fewer surprise VaR breaches and steadier risk
"""
            )

        day_pick = choice(
            "Compare a calm day vs April storm day (real GJR forecasts)",
            options=["Calm day (2025-07-15)", "Crash peak (2025-04-07)", "Post-rebound (2025-04-10)"],
            default="Crash peak (2025-04-07)",
            key="chain_day_pick",
            horizontal=True,
        )
        date_map = {
            "Calm day (2025-07-15)": "2025-07-15",
            "Crash peak (2025-04-07)": "2025-04-07",
            "Post-rebound (2025-04-10)": "2025-04-10",
        }
        chosen_str = date_map[day_pick]
        matched = oos[oos["Date"].dt.strftime("%Y-%m-%d") == chosen_str]
        gjr_var = float(matched["GJR_Var"].iloc[0]) if not matched.empty else 1.0

        c1, c2 = st.columns(2)
        with c1:
            portfolio_m = st.slider("Portfolio value ($M)", 0.5, 10.0, 1.0, 0.5, key="chain_port")
        with c2:
            target_vol = st.slider("Target annual vol (%)", 8.0, 25.0, 15.0, 1.0, key="chain_tvol")

        risk = compute_var_and_vol_target(
            forecast_var=gjr_var,
            portfolio_value=portfolio_m * 1_000_000.0,
            target_ann_vol_pct=target_vol,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric("GJR daily vol", f"{risk['daily_vol_pct']:.2f}%")
        with m2:
            metric("GJR annual vol", f"{risk['ann_vol_pct']:.1f}%")
        with m3:
            metric("1-day 95% VaR", f"${risk['var_dollars']:,.0f}", delta=f"{risk['var_pct']:.2f}% of fund")
        with m4:
            metric("Vol-target weight", f"{risk['capped_weight']:.2f}x", help="Capped at 1.50x max leverage")

        working(
            [
                f"Date = {chosen_str}  |  GJR forecast variance = {gjr_var:.3f}  ->  daily vol = {risk['daily_vol_pct']:.2f}%",
                f"1-day 95% VaR = 1.645 * {risk['daily_vol_pct']:.2f}% * ${portfolio_m:.1f}M = ${risk['var_dollars']:,.0f}",
                f"Target weight = min(1.50, {target_vol:.0f}% / {risk['ann_vol_pct']:.1f}%) = {risk['capped_weight']:.2f}x equity exposure",
            ]
        )

    with tab_files:
        st.markdown("**Exact assignment files (`assignment/task2/`)** — original market CSV stays completely untouched.")
        dataframe(TASK_ARTIFACTS_DF, hide_index=True)

        st.markdown("**Sample rows from `volatility_forecasts_evaluation.csv`**")
        preview = oos[
            ["Date", "Ret_Pct", "Realized_Var", "GARCH_Var", "GJR_Var", "GARCH_QLIKE", "GJR_QLIKE"]
        ].head(6).copy()
        preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")
        dataframe(preview.round(4), hide_index=True)

    with tab_bank:
        all_qas = all_volatility_questions()
        f1, f2 = st.columns(2)
        with f1:
            topic_filter = choice(
                "Topic",
                options=["All", "Returns", "GARCH", "GJR-GARCH", "Rolling", "Evaluation", "Chain & Risk", "Novice Traps"],
                default="All",
                key="vol_qa_topic",
            )
        with f2:
            type_filter = choice(
                "Question type",
                options=["All", "Conceptual", "Mathematical", "Numerical", "Scenario"],
                default="All",
                key="vol_qa_type",
                horizontal=True,
            )

        filtered = [
            q
            for q in all_qas
            if (topic_filter == "All" or q.topic == topic_filter)
            and (type_filter == "All" or q.q_type == type_filter)
        ]
        st.caption(f"Showing **{len(filtered)}** of {len(all_qas)} questions.")
        if filtered:
            render_interview_qa(filtered, key_prefix="qa_mastery", heading="Volatility forecasting Q&A drill")
        else:
            render_interview_qa(CROSS_TOPIC_SCENARIOS, key_prefix="qa_mastery_fallback", heading="Cross-topic scenarios")
