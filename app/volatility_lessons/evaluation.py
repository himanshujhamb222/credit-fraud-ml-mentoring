"""Lesson 6: Evaluation (QLIKE vs MSE) and the real S&P 500 2025 verdict."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from st_compat import choice, dataframe, metric
from volatility_lab.data import compute_oos_summary, filter_oos_regime
from volatility_lab.interview_bank import CORE_QA_BY_TOPIC
from volatility_lab.models import compute_loss_curves, compute_loss_point
from volatility_lessons.charts import loss_curves_chart, oos_volatility_and_qlike_charts
from volatility_lessons.ui import get_oos_data, lesson_header, render_interview_qa, working


def render() -> None:
    lesson_header(
        "6. Evaluation: QLIKE vs MSE & S&P 500 verdict",
        "Judge forecasts fairly under noisy variance proxies — and inspect the real 2025 results.",
        stage_badge=":blue-badge[Stage 6 — Out-of-sample evaluation]",
        takeaways=[
            "QLIKE scores proportional accuracy and punishes dangerous under-prediction.",
            "Top 5 shock days create >90% of total MSE on S&P 500.",
            "GJR-GARCH wins both QLIKE (-12.25%) and MSE (-14.12%).",
        ],
    )

    oos = get_oos_data()

    tab_math, tab_demo, tab_code, tab_qa = st.tabs(
        ["Intuition & math", "Interactive demo", "Code & limits", "Interview prep"]
    )

    with tab_math:
        st.markdown("**Layman intuition:** MSE panics over one crazy storm day; QLIKE scores proportional accuracy every day.")
        st.latex(
            r"\text{QLIKE}_t = \ln\!\left(\hat{\sigma}_t^2\right) + \frac{r_t^2}{\hat{\sigma}_t^2}, "
            r"\qquad\qquad "
            r"\text{MSE}_t = \left(r_t^2 - \hat{\sigma}_t^2\right)^2"
        )
        st.latex(
            r"\frac{\partial\,\text{QLIKE}}{\partial \hat{\sigma}_t^2} = \frac{1}{\hat{\sigma}_t^2} - \frac{r_t^2}{(\hat{\sigma}_t^2)^2} = 0 "
            r"\;\Longrightarrow\; \hat{\sigma}_t^{2\,*} = r_t^2"
        )
        with st.container(border=True):
            st.markdown(
                r"""
- **Under-predicting risk ($\hat{\sigma}_t^2 \ll r_t^2$):** ratio $r_t^2 / \hat{\sigma}_t^2$ explodes in QLIKE
- **Scale consistency (Patton 2011):** QLIKE preserves true model ranking under noisy $r_t^2$
- **MSE distortion:** squaring $(r_t^2 - \hat{\sigma}_t^2)$ lets 5 extreme days dominate `>90%` of score
"""
            )

    with tab_demo:
        st.markdown("### Part A — Real S&P 500 2025 out-of-sample verdict (236 days)")
        regime = choice(
            "Inspect market regime",
            options=["All 2025 (236d)", "Turbulent (Mar-May 2025)", "Calm regime"],
            default="All 2025 (236d)",
            key="eval_regime",
            horizontal=True,
        )
        slice_df = filter_oos_regime(oos, regime)
        stats = compute_oos_summary(slice_df)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            metric(
                "GJR mean QLIKE",
                f"{stats['gjr_qlike']:.4f}",
                delta=f"-{stats['qlike_improv_pct']:.2f}% vs GARCH ({stats['garch_qlike']:.4f})",
                delta_color="inverse",
            )
        with k2:
            metric(
                "GJR mean MSE",
                f"{stats['gjr_mse']:.2f}",
                delta=f"-{stats['mse_improv_pct']:.2f}% vs GARCH ({stats['garch_mse']:.2f})",
                delta_color="inverse",
            )
        with k3:
            metric("GJR QLIKE win rate", f"{stats['gjr_win_rate_pct']:.1f}%", delta=f"{stats['n_days']} days")
        with k4:
            metric(
                "Top-5 days share of MSE",
                f"{stats['top5_gjr_mse_share']:.1f}%",
                help="Share of total MSE driven by just 5 extreme return days",
            )

        oos_volatility_and_qlike_charts(slice_df, annotate_april=(regime != "Calm regime"))

        st.divider()
        st.markdown("### Part B — Live QLIKE vs MSE sensitivity playground")
        p1, p2 = st.columns(2)
        with p1:
            realized_ret = st.slider("Realized return r_t (%)", 0.5, 9.5, 3.0, 0.5, key="loss_ret")
        with p2:
            forecast_var = st.slider("Forecast variance h = sigma_hat^2", 0.5, 40.0, 4.0, 0.5, key="loss_fvar")

        pt = compute_loss_point(forecast_var=forecast_var, realized_return=realized_ret)
        opt_qlike = math.log(pt.realized_var) + 1.0
        excess_qlike = pt.qlike - opt_qlike

        working(
            [
                f"Realized proxy RV = ({realized_ret:.1f})^2 = {pt.realized_var:.2f}  |  Forecast h = {pt.forecast_var:.2f}  |  Ratio RV/h = {pt.ratio:.2f}x",
                f"QLIKE = ln({pt.forecast_var:.2f}) + {pt.realized_var:.2f}/{pt.forecast_var:.2f} = {pt.qlike:.3f}  (excess above optimum = {excess_qlike:.3f})",
                f"MSE   = ({pt.realized_var:.2f} - {pt.forecast_var:.2f})^2 = {pt.mse:.2f}",
            ]
        )

        curves_df = compute_loss_curves(realized_return=realized_ret)
        loss_curves_chart(
            curves_df,
            realized_var=pt.realized_var,
            forecast_var=pt.forecast_var,
            qlike_excess_pt=excess_qlike,
            mse_pt=pt.mse,
        )

    with tab_code:
        st.code(
            """import numpy as np

for m, col in [("GARCH", "GARCH_Var"), ("GJR", "GJR_Var")]:
    res[f"{m}_QLIKE"] = np.log(res[col]) + res["Realized_Var"] / res[col]
    res[f"{m}_MSE"] = (res["Realized_Var"] - res[col]) ** 2

print(res[["GARCH_QLIKE", "GJR_QLIKE", "GARCH_MSE", "GJR_MSE"]].mean().round(4))
res.to_csv("volatility_forecasts_evaluation.csv", index=False)
""",
            language="python",
        )
        comp = pd.DataFrame(
            [
                {"Property": "Sensitivity to 1 spike", "QLIKE": "Low (log + ratio)", "MSE": "Extreme (>90% in 5 days)"},
                {"Property": "Under-prediction penalty", "QLIKE": "Very steep (risk-safe)", "MSE": "Same as over-prediction"},
                {"Property": "Scale consistency", "QLIKE": "Consistent (Patton 2011)", "MSE": "Dominated by high-vol regimes"},
                {"Property": "S&P 500 2025 winner", "QLIKE": "GJR (0.8806 vs 1.0035)", "MSE": "GJR (37.32 vs 43.46)"},
            ]
        )
        dataframe(comp, hide_index=True)

    with tab_qa:
        render_interview_qa(CORE_QA_BY_TOPIC["Evaluation"], key_prefix="qa_eval")
