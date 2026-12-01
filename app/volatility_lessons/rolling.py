"""Lesson 5: Rolling 250-day trailing window & anti-leakage discipline."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from st_compat import dataframe, mermaid_chart, metric
from volatility_lab.interview_bank import CORE_QA_BY_TOPIC
from volatility_lab.models import rolling_window_frame, window_tradeoff_table
from volatility_lessons.charts import rolling_window_chart
from volatility_lessons.ui import (
    get_oos_data,
    get_sp500_data,
    lesson_header,
    render_interview_qa,
    working,
)


def render() -> None:
    lesson_header(
        "5. Rolling 250-day window & anti-leakage",
        "Predict day t strictly from yesterday's trailing 250 trading days — never peek ahead.",
        stage_badge=":violet-badge[Stage 5 — Adaptive validation]",
        takeaways=[
            "Trailing window [t-250, t-1] prevents look-ahead bias.",
            "486 returns - 250 warmup = 236 strictly unseen OOS days.",
            "Verify convergence_flag == 0 on every single refit (100% here).",
        ],
    )

    sp500 = get_sp500_data()
    oos = get_oos_data()

    tab_math, tab_demo, tab_code, tab_qa = st.tabs(
        ["Intuition & math", "Interactive demo", "Code & limits", "Interview prep"]
    )

    with tab_math:
        st.markdown("**Layman intuition:** Only read yesterday's newspaper before making today's weather forecast.")
        st.latex(
            r"\mathcal{W}_t = \{r_{t-250},\dots,r_{t-1}\} \xrightarrow{\;\text{MLE fit}\;} "
            r"\hat{\sigma}_t^2 = \mathbb{E}[r_t^2 \mid \mathcal{F}_{t-1}] \;\longleftrightarrow\; RV_t = r_t^2"
        )
        with st.container(border=True):
            st.markdown(
                r"""
- **$\mathcal{W}_t$:** strictly trailing 250-day slice (`~1 trading year`)
- **$h = 1$:** one-step-ahead forecast aligned to unseen trading day $t$
- **Convergence:** require `convergence_flag == 0` on all 236 windows
"""
            )

        st.markdown("**Causal alignment per rolling step**")
        mermaid_chart(
            """
flowchart LR
    Win["Trailing 250 days: t-250 to t-1"] --> Fit["Fit GARCH & GJR via MLE"]
    Fit --> Check["Check convergence_flag == 0"]
    Check --> Pred["1-step forecast sigma_hat_t^2"]
    Pred --> Score["Score vs unseen r_t^2 on day t"]
"""
        )

    with tab_demo:
        st.markdown("**Scrub through all 236 out-of-sample days** to inspect the exact training slice, forecasts, and convergence.")
        default_day = 69  # 2025-04-10 (right after the +9.52% rebound!)
        oos_step = st.slider(
            "Out-of-sample day (1 = 2024-12-31, 69 = 2025-04-10, 236 = 2025-12-09)",
            min_value=1,
            max_value=len(oos),
            value=min(default_day, len(oos)),
            step=1,
            key="roll_oos_step",
        )
        row = oos.iloc[oos_step - 1]
        target_date = pd.Timestamp(row["Date"])
        target_idx = 250 + (oos_step - 1)
        win_df = rolling_window_frame(sp500, target_idx=target_idx, window=250)

        train_dates = win_df[win_df["Role"] == "Training window [t-250, t-1]"]["Date"]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric("Target day t", target_date.strftime("%Y-%m-%d"))
        with m2:
            metric("GARCH forecast vol", f"{float(row['GARCH_Vol']):.1f}%")
        with m3:
            metric("GJR forecast vol", f"{float(row['GJR_Vol']):.1f}%")
        with m4:
            conv_ok = bool(row["GARCH_Conv"]) and bool(row["GJR_Conv"])
            metric("Convergence", "PASS (0)" if conv_ok else "FAIL")

        working(
            [
                f"Training window W_t : {train_dates.min().strftime('%Y-%m-%d')} .. {train_dates.max().strftime('%Y-%m-%d')}  (250 days)",
                f"Unseen target day t : {target_date.strftime('%Y-%m-%d')}  |  Realized r_t = {float(row['Ret_Pct']):+.2f}%  (RV_t = {float(row['Realized_Var']):.2f})",
                f"1-step forecasts    : GARCH = {float(row['GARCH_Var']):.3f} ({float(row['GARCH_Vol']):.1f}% ann.) | GJR = {float(row['GJR_Var']):.3f} ({float(row['GJR_Vol']):.1f}% ann.)",
                f"Day t QLIKE loss    : GARCH = {float(row['GARCH_QLIKE']):.3f} | GJR = {float(row['GJR_QLIKE']):.3f}",
            ]
        )

        rolling_window_chart(win_df, target_date=target_date)

        st.markdown("**Judgment Call 2: Why W = 250 trading days?**")
        dataframe(window_tradeoff_table(), hide_index=True)

    with tab_code:
        st.code(
            """W, rows = 250, []
for i in range(W, len(ret)):
    win = ret["Ret_Pct"].iloc[i - W : i]  # strictly [i-250 .. i-1], excludes day i!
    g = arch_model(win, vol="Garch", p=1, o=0, q=1, mean="Zero", rescale=False).fit(disp="off")
    j = arch_model(win, vol="Garch", p=1, o=1, q=1, mean="Zero", rescale=False).fit(disp="off")
    rows.append([
        ret["Date"].iloc[i], ret["Ret_Pct"].iloc[i], ret["Ret_Pct"].iloc[i] ** 2,
        g.forecast(horizon=1).variance.iloc[-1, 0],
        j.forecast(horizon=1).variance.iloc[-1, 0],
        g.convergence_flag == 0, j.convergence_flag == 0,
    ])
""",
            language="python",
        )
        pitfalls = pd.DataFrame(
            [
                {"Leakage / bug": "Full-sample fit", "Fix": "Fit strictly on trailing slice iloc[i-250:i]"},
                {"Leakage / bug": "Off-by-one iloc[i-250:i+1]", "Fix": "Exclude index i so r_t never enters its own fit"},
                {"Leakage / bug": "Ignoring convergence_flag", "Fix": "Log convergence_flag == 0 for every rolling step"},
                {"Leakage / bug": "Window too short (<100d)", "Fix": "Use 250d (~1 yr) for stable 4-parameter GJR MLE"},
            ]
        )
        dataframe(pitfalls, hide_index=True)

    with tab_qa:
        render_interview_qa(CORE_QA_BY_TOPIC["Rolling"], key_prefix="qa_rolling")
