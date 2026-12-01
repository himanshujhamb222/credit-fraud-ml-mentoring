"""Lesson 4: Asymmetric GJR-GARCH(1,1,1) — leverage effect, News Impact Curve, April 2025 case."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from st_compat import dataframe, metric
from volatility_lab.data import APRIL_2025_STORY
from volatility_lab.interview_bank import CORE_QA_BY_TOPIC
from volatility_lab.models import garch_one_step, gjr_one_step, news_impact_curves
from volatility_lessons.charts import news_impact_chart
from volatility_lessons.ui import lesson_header, render_interview_qa, working


def render() -> None:
    lesson_header(
        "4. Asymmetric GJR-GARCH(1,1,1)",
        "Add a one-way switch for negative shocks so crashes lift risk far more than rallies.",
        stage_badge=":red-badge[Stage 4 — Asymmetric upgrade (o = 1)]",
        takeaways=[
            "Leverage effect: bad news spikes equity volatility more than good news.",
            "Indicator I(r < 0) adds extra weight gamma only on down days.",
            "April 2025 proof: GJR jumps faster on -5.97%, avoids +9.52% overshoot.",
        ],
    )

    tab_math, tab_demo, tab_code, tab_qa = st.tabs(
        ["Intuition & math", "Interactive demo", "Code & limits", "Interview prep"]
    )

    with tab_math:
        st.markdown("**Layman intuition:** Markets take the stairs up and the elevator down — GJR-GARCH adds a panic switch.")
        st.latex(
            r"\sigma_t^2 = \omega + \Big(\alpha + \gamma\,\mathbb{I}(r_{t-1} < 0)\Big)\,r_{t-1}^2 + \beta\,\sigma_{t-1}^2"
        )
        st.latex(
            r"\text{Impact} = \begin{cases} \alpha & r_{t-1} \ge 0 \text{ (good news)} \\ \alpha + \gamma & r_{t-1} < 0 \text{ (bad news)} \end{cases}"
            r"\qquad\qquad \alpha + \tfrac{1}{2}\gamma + \beta < 1"
        )
        with st.container(border=True):
            st.markdown(
                r"""
- **$\mathbb{I}(r_{t-1}<0)$:** `1` on red down-days, `0` on green up-days
- **$\gamma > 0$:** extra leverage boost triggered only by negative shocks
- **$\alpha + \frac{1}{2}\gamma + \beta < 1$:** stationarity (down-days happen ~50% of time)
"""
            )

    with tab_demo:
        st.markdown("**Drag the shock slider from `-6%` to `+9.5%`** to watch symmetric GARCH overshoot on rallies while GJR stays tilted.")
        c1, c2, c3 = st.columns(3)
        with c1:
            shock = st.slider("Today's return shock (%)", -9.5, 9.5, -6.0, 0.5, key="gjr_shock")
        with c2:
            gamma = st.slider("Leverage boost (gamma)", 0.00, 0.30, 0.18, 0.02, key="gjr_gamma")
        with c3:
            alpha_gjr = st.slider("Up-day weight (alpha)", 0.00, 0.15, 0.02, 0.01, key="gjr_alpha")

        omega, beta, prev_var = 0.05, 0.84, 1.00
        alpha_garch = alpha_gjr + 0.5 * gamma  # comparable average shock weight

        g_res = garch_one_step(
            omega=omega,
            alpha=alpha_garch,
            beta=beta,
            prev_return=shock,
            prev_var=prev_var,
        )
        j_res = gjr_one_step(
            omega=omega,
            alpha=alpha_gjr,
            gamma=gamma,
            beta=beta,
            prev_return=shock,
            prev_var=prev_var,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric("Indicator I(r < 0)", "1 (ON)" if j_res.is_negative else "0 (OFF)")
        with m2:
            metric("GJR shock weight", f"{j_res.effective_shock_weight:.2f}")
        with m3:
            metric("GJR annualized vol", f"{j_res.next_ann_vol:.1f}%")
        with m4:
            metric(
                "GARCH annualized vol",
                f"{g_res.next_ann_vol:.1f}%",
                delta=f"{g_res.next_ann_vol - j_res.next_ann_vol:+.1f}% vs GJR",
            )

        working(
            [
                f"I({shock:+.1f} < 0) = {1 if j_res.is_negative else 0}  ->  weight = {alpha_gjr:.2f} + {gamma:.2f}*{1 if j_res.is_negative else 0} = {j_res.effective_shock_weight:.2f}",
                f"GJR   var = {omega:.2f} + {j_res.effective_shock_weight:.2f}*({shock:+.1f})^2 + {beta:.2f}*{prev_var:.2f} = {j_res.next_var:.2f}  ({j_res.next_ann_vol:.1f}% ann.)",
                f"GARCH var = {omega:.2f} + {alpha_garch:.2f}*({shock:+.1f})^2 + {beta:.2f}*{prev_var:.2f} = {g_res.next_var:.2f}  ({g_res.next_ann_vol:.1f}% ann.)",
            ]
        )

        nic_df = news_impact_curves(
            omega=omega,
            alpha_garch=alpha_garch,
            beta_garch=beta,
            alpha_gjr=alpha_gjr,
            gamma_gjr=gamma,
            beta_gjr=beta,
            prev_var=prev_var,
        )
        news_impact_chart(nic_df, current_shock=shock)

        st.markdown("**Real S&P 500 April 2025 stress test (from `volatility_forecasts_evaluation.csv`)**")
        dataframe(pd.DataFrame(APRIL_2025_STORY), hide_index=True)

    with tab_code:
        st.code(
            """from arch import arch_model

# Asymmetric GJR-GARCH(1,1,1): set o=1 to add gamma * I(r_{t-1} < 0) * r_{t-1}^2
gjr = arch_model(win_returns, vol="Garch", p=1, o=1, q=1, mean="Zero", rescale=False)
fit = gjr.fit(disp="off")
next_var = fit.forecast(horizon=1).variance.iloc[-1, 0]
""",
            language="python",
        )
        comp = pd.DataFrame(
            [
                {"Axis": "Parameters", "GARCH(1,1)": "3 (omega, alpha, beta)", "GJR-GARCH(1,1,1)": "4 (adds gamma)"},
                {"Axis": "News Impact Curve", "GARCH(1,1)": "Symmetric U-shape", "GJR-GARCH(1,1,1)": "Tilted V (steeper on drops)"},
                {"Axis": "Apr 4 crash (-5.97%)", "GARCH(1,1)": "46.5% forecast vol", "GJR-GARCH(1,1,1)": "60.1% faster protection"},
                {"Axis": "Apr 9 rally (+9.52%)", "GARCH(1,1)": "Overshoots to 75.0%", "GJR-GARCH(1,1,1)": "Disciplined at 51.0%"},
            ]
        )
        dataframe(comp, hide_index=True)

    with tab_qa:
        render_interview_qa(CORE_QA_BY_TOPIC["GJR-GARCH"], key_prefix="qa_gjr")
