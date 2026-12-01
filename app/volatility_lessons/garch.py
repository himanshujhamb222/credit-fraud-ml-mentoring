"""Lesson 3: Symmetric GARCH(1,1) — baseline model, equations, and shock-decay demo."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from st_compat import choice, dataframe, metric
from volatility_lab.interview_bank import CORE_QA_BY_TOPIC
from volatility_lab.models import garch_impulse_response, garch_one_step
from volatility_lessons.charts import garch_decay_chart
from volatility_lessons.ui import lesson_header, render_interview_qa, working


def render() -> None:
    lesson_header(
        "3. Symmetric GARCH(1,1) baseline",
        "Tomorrow's variance blends a calm floor, today's squared shock, and yesterday's forecast.",
        stage_badge=":orange-badge[Stage 3 — Core benchmark (o = 0)]",
        takeaways=[
            "Three weights: omega (floor), alpha (shock), beta (memory).",
            "Covariance stationarity requires alpha + beta < 1.",
            "Key flaw: squaring r_{t-1} treats crashes and rallies identically.",
        ],
    )

    tab_math, tab_demo, tab_code, tab_qa = st.tabs(
        ["Intuition & math", "Interactive demo", "Code & limits", "Interview prep"]
    )

    with tab_math:
        st.markdown("**Layman intuition:** Tomorrow's storm risk = quiet baseline + today's surprise + yesterday's lingering mood.")
        st.latex(
            r"\sigma_t^2 = \omega + \alpha\,r_{t-1}^2 + \beta\,\sigma_{t-1}^2"
        )
        st.latex(
            r"\text{Stationarity: } \alpha + \beta < 1, \qquad "
            r"\bar{\sigma}^2 = \frac{\omega}{1 - \alpha - \beta}, \qquad "
            r"h_{1/2} = \frac{\ln(0.5)}{\ln(\alpha + \beta)}"
        )
        with st.container(border=True):
            st.markdown(
                r"""
- **$\omega > 0$:** baseline variance floor pulling volatility back to normal
- **$\alpha$ (ARCH):** how fast today's shock $r_{t-1}^2$ spikes tomorrow's risk
- **$\beta$ (GARCH):** how slowly yesterday's risk $\sigma_{t-1}^2$ fades out
- **Blind spot:** $(-5)^2 = (+5)^2 = 25$ — sign is erased!
"""
            )

    with tab_demo:
        st.markdown("**Flip the shock sign below** to prove GARCH(1,1) produces the exact same volatility for crashes and rallies.")
        c1, c2, c3 = st.columns(3)
        with c1:
            alpha = st.slider("Shock weight (alpha)", 0.02, 0.25, 0.10, 0.01, key="garch_alpha")
        with c2:
            beta = st.slider("Memory weight (beta)", 0.50, 0.94, 0.85, 0.01, key="garch_beta")
        with c3:
            mag = st.slider("Shock size |r_{t-1}| (%)", 0.5, 9.5, 5.0, 0.5, key="garch_mag")

        sign_pick = choice(
            "Shock direction",
            options=["Negative crash (-)", "Positive rally (+)"],
            default="Negative crash (-)",
            key="garch_sign",
            horizontal=True,
        )
        shock = -mag if "Negative" in sign_pick else mag
        omega, prev_var = 0.05, 1.00

        res = garch_one_step(
            omega=omega,
            alpha=alpha,
            beta=beta,
            prev_return=shock,
            prev_var=prev_var,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric("Next variance", f"{res.next_var:.2f}")
        with m2:
            metric("Annualized vol", f"{res.next_ann_vol:.1f}%")
        with m3:
            metric("Persistence (a + b)", f"{res.persistence:.2f}", delta="Stationary" if res.is_stationary else "Explosive!")
        with m4:
            hl = f"{res.half_life_days:.1f} d" if res.half_life_days is not None else "Infinite"
            metric("Shock half-life", hl)

        working(
            [
                f"sigma_t^2 = omega + alpha * (r_{{t-1}})^2 + beta * sigma_{{t-1}}^2",
                f"sigma_t^2 = {omega:.2f} + {alpha:.2f} * ({shock:+.1f})^2 + {beta:.2f} * {prev_var:.2f}",
                f"sigma_t^2 = {omega:.2f} + {alpha * shock**2:.2f} + {beta * prev_var:.2f} = {res.next_var:.3f}",
                f"Ann. Vol  = sqrt(252 * {res.next_var:.3f}) = {res.next_ann_vol:.2f}%   (same for {-shock:+.1f}%!)",
            ]
        )

        decay_df = garch_impulse_response(
            omega=omega,
            alpha=alpha,
            beta=beta,
            shock_return=shock,
            prev_var=prev_var,
            horizon=25,
        )
        garch_decay_chart(decay_df, long_run_vol=res.long_run_ann_vol, shock_return=shock)

    with tab_code:
        st.code(
            """from arch import arch_model

# Symmetric GARCH(1,1): o=0 disables the asymmetric leverage term
model = arch_model(win_returns, vol="Garch", p=1, o=0, q=1, mean="Zero", rescale=False)
fit = model.fit(disp="off")
next_var = fit.forecast(horizon=1).variance.iloc[-1, 0]
converged = (fit.convergence_flag == 0)
""",
            language="python",
        )
        lim = pd.DataFrame(
            [
                {"Limit": "Sign-blind shocks", "Impact": "Overshoots vol after big +9.5% relief rallies"},
                {"Limit": "Static parameters", "Impact": "Must refit in rolling windows as regimes shift"},
                {"Limit": "Gaussian errors", "Impact": "Can understate extreme tail crashes vs Student-t"},
                {"Limit": "Explosive boundary", "Impact": "Near alpha + beta = 1, shocks barely decay"},
            ]
        )
        dataframe(lim, hide_index=True)

    with tab_qa:
        render_interview_qa(CORE_QA_BY_TOPIC["GARCH"], key_prefix="qa_garch")
