"""Vega/Altair chart builders for the Adaptive Volatility Forecasting lab."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from st_compat import altair_chart


def _style(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Apply clean typography, generous padding, and zero border clutter."""
    return (
        chart.configure_title(
            fontSize=14,
            subtitleFontSize=12,
            subtitleColor="#52606d",
            anchor="start",
            offset=10,
        )
        .configure_axis(labelFontSize=11, titleFontSize=12, titlePadding=8, labelPadding=5)
        .configure_legend(labelFontSize=11, titleFontSize=11, symbolSize=90, padding=6)
        .configure_view(strokeWidth=0)
    )


def sp500_regimes_chart(df: pd.DataFrame) -> None:
    """Two-panel visual: S&P 500 Close price and daily % returns with March-May 2025 storm band."""
    storm_band = pd.DataFrame(
        [{"start": pd.Timestamp("2025-03-01"), "end": pd.Timestamp("2025-05-31")}]
    )
    band = (
        alt.Chart(storm_band)
        .mark_rect(color="#fee2e2", opacity=0.55)
        .encode(x="start:T", x2="end:T")
    )

    price_line = (
        alt.Chart(df)
        .mark_line(color="#1f6f8b", strokeWidth=2.0)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Close:Q", title="S&P 500 Close", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                alt.Tooltip("Close:Q", format=",.2f"),
                alt.Tooltip("Ret_Pct:Q", title="Return (%)", format=".2f"),
            ],
        )
    )
    storm_lbl = (
        alt.Chart(
            pd.DataFrame(
                [
                    {
                        "Date": pd.Timestamp("2025-04-15"),
                        "Close": float(df["Close"].max()) * 0.99,
                        "text": "Turbulent storm (Mar-May 2025)",
                    }
                ]
            )
        )
        .mark_text(align="center", fontSize=11, fontWeight="bold", color="#b83227")
        .encode(x="Date:T", y="Close:Q", text="text:N")
    )
    price_chart = alt.layer(band, price_line, storm_lbl).properties(
        title=alt.TitleParams(
            "1. S&P 500 price path (2024-2025)",
            subtitle="Calm 2024 uptrend vs sharp April 2025 sell-off and whipsaw rebound",
        ),
        height=210,
    )
    altair_chart(_style(price_chart))

    ret_df = df.dropna(subset=["Ret_Pct"]).copy()
    ret_df["Direction"] = ret_df["Ret_Pct"].map(lambda v: "Up day" if v >= 0 else "Down day")
    ret_bars = (
        alt.Chart(ret_df)
        .mark_bar(size=2.2)
        .encode(
            x=alt.X("Date:T", title="Trading date"),
            y=alt.Y("Ret_Pct:Q", title="Daily return (%)"),
            color=alt.Color(
                "Direction:N",
                title=None,
                scale=alt.Scale(domain=["Up day", "Down day"], range=["#2a9d6f", "#d9483b"]),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                alt.Tooltip("Ret_Pct:Q", title="Return (%)", format=".2f"),
                alt.Tooltip("Realized_Var:Q", title="r_t^2", format=".2f"),
            ],
        )
    )
    ret_chart = alt.layer(band, ret_bars).properties(
        title=alt.TitleParams(
            "2. Daily percentage returns — notice volatility clustering",
            subtitle="Quiet +/-1% days cluster together; huge +/-6% to +9.5% swings burst together",
        ),
        height=210,
    )
    altair_chart(_style(ret_chart))


def returns_histogram_chart(df: pd.DataFrame, *, as_percent: bool = True) -> None:
    """Histogram of daily returns comparing decimal vs 100x percentage scale."""
    clean = df.dropna(subset=["Ret_Pct"]).copy()
    col = "Ret_Pct" if as_percent else "Ret_Dec"
    x_title = "Daily return r_t (%)" if as_percent else "Raw decimal return (r_t / 100)"
    hist = (
        alt.Chart(clean)
        .mark_bar(color="#1f6f8b", opacity=0.82)
        .encode(
            x=alt.X(f"{col}:Q", bin=alt.Bin(maxbins=35), title=x_title),
            y=alt.Y("count():Q", title="Trading days"),
            tooltip=[alt.Tooltip("count():Q", title="Days")],
        )
    )
    zero_rule = (
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color="#d9483b", strokeDash=[5, 4], strokeWidth=1.8)
        .encode(x="x:Q")
    )
    chart = alt.layer(hist, zero_rule).properties(
        title=alt.TitleParams(
            "Return distribution (heavy tails drive volatility bursts)",
            subtitle="Same shape, 100x cleaner numerical scale for GARCH MLE optimization",
        ),
        height=240,
    )
    altair_chart(_style(chart))


def garch_decay_chart(
    decay_df: pd.DataFrame,
    *,
    long_run_vol: float | None,
    shock_return: float,
) -> None:
    """Multi-day impulse response of GARCH(1,1) annualized volatility after a single shock."""
    line = (
        alt.Chart(decay_df)
        .mark_line(point=True, color="#1f6f8b", strokeWidth=2.4)
        .encode(
            x=alt.X("Day:Q", title="Days after shock"),
            y=alt.Y("Annualized Vol (%):Q", title="Annualized volatility (%)", scale=alt.Scale(zero=False)),
            tooltip=["Day:Q", alt.Tooltip("Annualized Vol (%):Q", format=".2f")],
        )
    )
    layers: list[alt.Chart] = [line]
    if long_run_vol is not None:
        lr_rule = (
            alt.Chart(pd.DataFrame({"y": [long_run_vol]}))
            .mark_rule(color="#2a9d6f", strokeDash=[6, 4], strokeWidth=2.0)
            .encode(y="y:Q")
        )
        lr_lbl = (
            alt.Chart(
                pd.DataFrame(
                    {
                        "x": [float(decay_df["Day"].max())],
                        "y": [long_run_vol],
                        "text": [f"Long-run vol = {long_run_vol:.1f}%"],
                    }
                )
            )
            .mark_text(align="right", dy=-7, fontSize=11, fontWeight="bold", color="#1b7a56")
            .encode(x="x:Q", y="y:Q", text="text:N")
        )
        layers.extend([lr_rule, lr_lbl])

    chart = alt.layer(*layers).properties(
        title=alt.TitleParams(
            f"GARCH(1,1) shock decay after a {shock_return:+.1f}% day",
            subtitle="Volatility jumps on Day 1, then decays geometrically toward long-run vol",
        ),
        height=280,
    )
    altair_chart(_style(chart))


def news_impact_chart(nic_df: pd.DataFrame, *, current_shock: float) -> None:
    """News Impact Curve comparing symmetric U-shape (GARCH) vs asymmetric V-shape (GJR-GARCH)."""
    lines = (
        alt.Chart(nic_df)
        .mark_line(strokeWidth=2.6)
        .encode(
            x=alt.X("Shock (%):Q", title="Today's return shock r_{t-1} (%)", scale=alt.Scale(domain=[-10, 10])),
            y=alt.Y("Annualized Vol (%):Q", title="Tomorrow's forecast vol (%)"),
            color=alt.Color(
                "Model:N",
                title=None,
                scale=alt.Scale(
                    domain=["GARCH(1,1) — Symmetric", "GJR-GARCH(1,1,1) — Asymmetric"],
                    range=["#e08e26", "#1f6f8b"],
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            strokeDash=alt.StrokeDash(
                "Model:N",
                scale=alt.Scale(
                    domain=["GARCH(1,1) — Symmetric", "GJR-GARCH(1,1,1) — Asymmetric"],
                    range=[[6, 4], [1, 0]],
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=["Model:N", alt.Tooltip("Shock (%):Q", format="+.1f"), alt.Tooltip("Annualized Vol (%):Q", format=".2f")],
        )
    )
    zero_rule = (
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color="#94a3b8", strokeDash=[3, 3], strokeWidth=1.2)
        .encode(x="x:Q")
    )
    probe_rule = (
        alt.Chart(pd.DataFrame({"x": [current_shock]}))
        .mark_rule(color="#d9483b", strokeWidth=2.0)
        .encode(x="x:Q")
    )
    probe_lbl = (
        alt.Chart(
            pd.DataFrame(
                {
                    "x": [current_shock],
                    "y": [float(nic_df["Annualized Vol (%)"].max()) * 0.96],
                    "text": [f"Today = {current_shock:+.1f}%"],
                }
            )
        )
        .mark_text(
            align="left" if current_shock < 4.0 else "right",
            dx=6 if current_shock < 4.0 else -6,
            fontSize=11,
            fontWeight="bold",
            color="#b83227",
        )
        .encode(x="x:Q", y="y:Q", text="text:N")
    )
    chart = alt.layer(zero_rule, lines, probe_rule, probe_lbl).properties(
        title=alt.TitleParams(
            "News Impact Curve: symmetric U vs asymmetric leverage slope",
            subtitle="Left side (crashes) rises steeply for GJR-GARCH; right side (rallies) stays calm",
        ),
        height=310,
    )
    altair_chart(_style(chart))


def rolling_window_chart(win_df: pd.DataFrame, *, target_date: pd.Timestamp) -> None:
    """Visual timeline showing strictly trailing 250-day window, day t forecast, and blocked future."""
    bars = (
        alt.Chart(win_df)
        .mark_bar(size=2.6)
        .encode(
            x=alt.X("Date:T", title="Trading date"),
            y=alt.Y("Ret_Pct:Q", title="Daily return (%)"),
            color=alt.Color(
                "Role:N",
                title=None,
                scale=alt.Scale(
                    domain=[
                        "Expired history",
                        "Training window [t-250, t-1]",
                        "Forecast target day t",
                        "Unseen future (blocked)",
                    ],
                    range=["#cbd5e1", "#1f6f8b", "#d9483b", "#e2e8f0"],
                ),
                legend=alt.Legend(orient="top", columns=2),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                alt.Tooltip("Ret_Pct:Q", title="Return (%)", format=".2f"),
                "Role:N",
            ],
        )
    )
    target_rule = (
        alt.Chart(pd.DataFrame({"Date": [target_date]}))
        .mark_rule(color="#d9483b", strokeDash=[5, 3], strokeWidth=2.0)
        .encode(x="Date:T")
    )
    chart = alt.layer(bars, target_rule).properties(
        title=alt.TitleParams(
            f"Leakage-free rolling window predicting {target_date.strftime('%Y-%m-%d')}",
            subtitle="Blue = 250 past days used to fit · Red line = unseen target day t · Gray = untouched",
        ),
        height=270,
    )
    altair_chart(_style(chart))


def loss_curves_chart(
    curves_df: pd.DataFrame,
    *,
    realized_var: float,
    forecast_var: float,
    qlike_excess_pt: float,
    mse_pt: float,
) -> None:
    """Side-by-side QLIKE (asymmetric) vs MSE (symmetric quadratic) loss curves."""
    col1, col2 = st.columns(2)
    with col1:
        q_line = (
            alt.Chart(curves_df)
            .mark_line(color="#1f6f8b", strokeWidth=2.4)
            .encode(
                x=alt.X("Forecast Variance:Q", title="Forecast variance h"),
                y=alt.Y("Excess QLIKE:Q", title="Excess QLIKE above optimum"),
                tooltip=[
                    alt.Tooltip("Forecast Variance:Q", format=".2f"),
                    alt.Tooltip("Raw QLIKE:Q", format=".3f"),
                ],
            )
        )
        truth_rule = (
            alt.Chart(pd.DataFrame({"x": [realized_var]}))
            .mark_rule(color="#2a9d6f", strokeDash=[5, 4], strokeWidth=1.8)
            .encode(x="x:Q")
        )
        pt = (
            alt.Chart(pd.DataFrame({"x": [forecast_var], "y": [qlike_excess_pt]}))
            .mark_circle(color="#d9483b", size=140, stroke="#ffffff", strokeWidth=1.2)
            .encode(x="x:Q", y="y:Q")
        )
        q_chart = alt.layer(q_line, truth_rule, pt).properties(
            title=alt.TitleParams(
                "QLIKE loss (steep penalty for under-forecasting)",
                subtitle=f"Green line = truth RV ({realized_var:.2f}) · Red dot = your forecast ({forecast_var:.2f})",
            ),
            height=265,
        )
        altair_chart(_style(q_chart))

    with col2:
        m_line = (
            alt.Chart(curves_df)
            .mark_line(color="#e08e26", strokeWidth=2.4)
            .encode(
                x=alt.X("Forecast Variance:Q", title="Forecast variance h"),
                y=alt.Y("MSE:Q", title="Squared error (RV - h)^2"),
                tooltip=[
                    alt.Tooltip("Forecast Variance:Q", format=".2f"),
                    alt.Tooltip("MSE:Q", format=".2f"),
                ],
            )
        )
        truth_rule2 = (
            alt.Chart(pd.DataFrame({"x": [realized_var]}))
            .mark_rule(color="#2a9d6f", strokeDash=[5, 4], strokeWidth=1.8)
            .encode(x="x:Q")
        )
        pt2 = (
            alt.Chart(pd.DataFrame({"x": [forecast_var], "y": [mse_pt]}))
            .mark_circle(color="#d9483b", size=140, stroke="#ffffff", strokeWidth=1.2)
            .encode(x="x:Q", y="y:Q")
        )
        m_chart = alt.layer(m_line, truth_rule2, pt2).properties(
            title=alt.TitleParams(
                "MSE loss (explodes quadratically on extreme spikes)",
                subtitle="Treats under- and over-prediction identically; 1 giant day swamps 200 calm days",
            ),
            height=265,
        )
        altair_chart(_style(m_chart))


def oos_volatility_and_qlike_charts(ev_df: pd.DataFrame, *, annotate_april: bool = True) -> None:
    """Two-panel S&P 500 OOS comparison: annualized volatility forecasts + cumulative QLIKE loss."""
    vol_long = ev_df.melt(
        id_vars=["Date", "Ret_Pct"],
        value_vars=["GARCH_Vol", "GJR_Vol"],
        var_name="Series",
        value_name="Annualized Vol (%)",
    )
    vol_long["Model"] = vol_long["Series"].map(
        {"GARCH_Vol": "GARCH(1,1) — Symmetric", "GJR_Vol": "GJR-GARCH(1,1,1) — Asymmetric"}
    )

    vol_lines = (
        alt.Chart(vol_long)
        .mark_line(strokeWidth=2.1)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Annualized Vol (%):Q", title="Annualized vol (%)"),
            color=alt.Color(
                "Model:N",
                title=None,
                scale=alt.Scale(
                    domain=["GARCH(1,1) — Symmetric", "GJR-GARCH(1,1,1) — Asymmetric"],
                    range=["#e08e26", "#1f6f8b"],
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                "Model:N",
                alt.Tooltip("Annualized Vol (%):Q", format=".2f"),
                alt.Tooltip("Ret_Pct:Q", title="Day Return (%)", format="+.2f"),
            ],
        )
    )
    vol_layers: list[alt.Chart] = [vol_lines]
    if annotate_april and not ev_df[ev_df["Date"] == pd.Timestamp("2025-04-10")].empty:
        ann_df = pd.DataFrame(
            [
                {
                    "Date": pd.Timestamp("2025-04-07"),
                    "y": 60.12,
                    "text": "Crash -> GJR 60.1%",
                    "color": "#1f6f8b",
                    "align": "right",
                    "dx": -8,
                    "dy": -6,
                },
                {
                    "Date": pd.Timestamp("2025-04-10"),
                    "y": 74.95,
                    "text": "+9.5% rally -> GARCH overshoots 75.0%",
                    "color": "#b45309",
                    "align": "left",
                    "dx": 8,
                    "dy": -4,
                },
            ]
        )
        for _, row in ann_df.iterrows():
            vol_layers.append(
                alt.Chart(pd.DataFrame([row]))
                .mark_circle(size=90, color=str(row["color"]), stroke="#ffffff", strokeWidth=1.0)
                .encode(x="Date:T", y="y:Q")
            )
            vol_layers.append(
                alt.Chart(pd.DataFrame([row]))
                .mark_text(
                    align=str(row["align"]),
                    dx=int(row["dx"]),
                    dy=int(row["dy"]),
                    fontSize=11,
                    fontWeight="bold",
                    color=str(row["color"]),
                )
                .encode(x="Date:T", y="y:Q", text="text:N")
            )

    vol_chart = alt.layer(*vol_layers).properties(
        title=alt.TitleParams(
            "1. Rolling 1-step-ahead annualized volatility forecasts (%)",
            subtitle="GJR reacts faster to negative crashes and avoids overshooting on positive rebounds",
        ),
        height=265,
    )
    altair_chart(_style(vol_chart))

    qlike_long = ev_df.melt(
        id_vars=["Date"],
        value_vars=["GARCH_CumQLIKE", "GJR_CumQLIKE"],
        var_name="Series",
        value_name="Cumulative QLIKE",
    )
    qlike_long["Model"] = qlike_long["Series"].map(
        {"GARCH_CumQLIKE": "GARCH(1,1) — Symmetric", "GJR_CumQLIKE": "GJR-GARCH(1,1,1) — Asymmetric"}
    )
    qlike_chart = (
        alt.Chart(qlike_long)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("Date:T", title="Out-of-sample date"),
            y=alt.Y("Cumulative QLIKE:Q", title="Cumulative QLIKE (lower is better)"),
            color=alt.Color(
                "Model:N",
                title=None,
                scale=alt.Scale(
                    domain=["GARCH(1,1) — Symmetric", "GJR-GARCH(1,1,1) — Asymmetric"],
                    range=["#e08e26", "#1f6f8b"],
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("Date:T", format="%Y-%m-%d"),
                "Model:N",
                alt.Tooltip("Cumulative QLIKE:Q", format=".2f"),
            ],
        )
        .properties(
            title=alt.TitleParams(
                "2. Cumulative out-of-sample QLIKE loss (lower is better)",
                subtitle="GJR-GARCH stays below GARCH across both turbulent spring and calm summer/fall",
            ),
            height=245,
        )
    )
    altair_chart(_style(qlike_chart))
