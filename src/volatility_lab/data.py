"""Real S&P 500 (2024-2025) task2 data loaders, regime slicing, and summary tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TASK2_DIR = _REPO_ROOT / "assignment" / "task2"
SP500_CSV = _TASK2_DIR / "sp500_ohlcv_2024_2025.csv"
EVAL_CSV = _TASK2_DIR / "volatility_forecasts_evaluation.csv"

TURBULENT_START = pd.Timestamp("2025-03-01")
TURBULENT_END = pd.Timestamp("2025-05-31")

JUDGMENT_CALLS_DF = pd.DataFrame(
    [
        {
            "Decision": "1. Model specification",
            "Options": "GARCH(1,1) (o=0) vs GJR-GARCH(1,1,1) (o=1)",
            "Trade-off": "Symmetric baseline vs leverage term for negative shocks",
        },
        {
            "Decision": "2. Estimation window",
            "Options": "Strictly trailing 250-day rolling window (~1 yr)",
            "Trade-off": "Faster regime adaptation vs MLE stability & convergence",
        },
        {
            "Decision": "3. Loss metrics",
            "Options": "QLIKE + MSE against squared-return proxy r_t^2",
            "Trade-off": "QLIKE robust to noisy proxies; MSE spike-sensitive",
        },
    ]
)

NOVICE_VS_EXPERT_DF = pd.DataFrame(
    [
        {
            "Step": "Data & returns",
            "Novice pitfall": "Forward-fills holidays; leaves decimal returns unscaled",
            "Expert workflow": "Keeps genuine calendar gaps; scales returns by 100x",
        },
        {
            "Step": "Model choice",
            "Novice pitfall": "Fits symmetric GARCH in-sample across all dates",
            "Expert workflow": "Tests asymmetric GJR-GARCH on unseen OOS days",
        },
        {
            "Step": "Validation",
            "Novice pitfall": "Leaks day t into window; skips convergence checks",
            "Expert workflow": "Strict [t-250, t-1] window; verifies convergence_flag == 0",
        },
        {
            "Step": "Evaluation",
            "Novice pitfall": "Picks winner from MSE alone (1 spike dominates)",
            "Expert workflow": "Compares QLIKE & MSE across calm and storm regimes",
        },
    ]
)

TASK_ARTIFACTS_DF = pd.DataFrame(
    [
        {
            "File": "sp500_ohlcv_2024_2025.csv",
            "Role": "Input (read-only)",
            "Contents": "487 S&P 500 daily OHLCV rows (2024-01-02 to 2025-12-09)",
        },
        {
            "File": "task1_starter.ipynb",
            "Role": "Starter template",
            "Contents": "6-section scaffold with econometric prompts",
        },
        {
            "File": "task1_volatility_forecasting.ipynb",
            "Role": "Final notebook",
            "Contents": "Executed pipeline, rolling fits, charts, and findings",
        },
        {
            "File": "volatility_forecasts_evaluation.csv",
            "Role": "Final output CSV",
            "Contents": "236 OOS forecasts, convergence flags, RV, QLIKE & MSE",
        },
    ]
)

APRIL_2025_STORY = [
    {
        "Date": "2025-04-03",
        "Event": "Tariff sell-off begins",
        "Return (%)": -4.84,
        "GARCH Vol (%)": 14.86,
        "GJR Vol (%)": 16.00,
    },
    {
        "Date": "2025-04-04",
        "Event": "Second crash day",
        "Return (%)": -5.97,
        "GARCH Vol (%)": 28.30,
        "GJR Vol (%)": 37.23,
    },
    {
        "Date": "2025-04-07",
        "Event": "GJR reacts faster to crash",
        "Return (%)": -0.23,
        "GARCH Vol (%)": 46.50,
        "GJR Vol (%)": 60.12,
    },
    {
        "Date": "2025-04-09",
        "Event": "Historic +9.52% rebound",
        "Return (%)": 9.52,
        "GARCH Vol (%)": 39.38,
        "GJR Vol (%)": 51.22,
    },
    {
        "Date": "2025-04-10",
        "Event": "GARCH overshoots on rally!",
        "Return (%)": -3.46,
        "GARCH Vol (%)": 74.95,
        "GJR Vol (%)": 51.00,
    },
]


def load_sp500_returns(csv_path: Path = SP500_CSV) -> pd.DataFrame:
    """Load S&P 500 OHLCV, validate chronological order, and compute percentage daily returns."""
    df = (
        pd.read_csv(csv_path, parse_dates=["Date"])
        .sort_values("Date")
        .drop_duplicates("Date")
        .dropna(subset=["Close"])
        .reset_index(drop=True)
    )
    df["Gap_Days"] = df["Date"].diff().dt.days.fillna(0).astype(int)
    df["Ret_Dec"] = df["Close"].pct_change()
    df["Ret_Pct"] = df["Ret_Dec"] * 100.0
    df["Realized_Var"] = df["Ret_Pct"] ** 2
    df["Regime"] = np.where(
        (df["Date"] >= TURBULENT_START) & (df["Date"] <= TURBULENT_END),
        "Turbulent (Mar-May 2025)",
        "Calm regime",
    )
    return df


def load_oos_evaluation(csv_path: Path = EVAL_CSV) -> pd.DataFrame:
    """Load precomputed 236-day OOS forecast evaluation table with annualized vol & cum QLIKE."""
    ev = pd.read_csv(csv_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    ev["GARCH_Vol"] = np.sqrt(ev["GARCH_Var"] * 252.0)
    ev["GJR_Vol"] = np.sqrt(ev["GJR_Var"] * 252.0)
    ev["Realized_Abs_Ann"] = np.sqrt(ev["Realized_Var"] * 252.0)
    ev["GARCH_CumQLIKE"] = ev["GARCH_QLIKE"].cumsum()
    ev["GJR_CumQLIKE"] = ev["GJR_QLIKE"].cumsum()
    ev["QLIKE_Diff"] = ev["GARCH_QLIKE"] - ev["GJR_QLIKE"]
    ev["GJR_Wins_QLIKE"] = ev["GJR_QLIKE"] < ev["GARCH_QLIKE"]
    ev["Regime"] = np.where(
        (ev["Date"] >= TURBULENT_START) & (ev["Date"] <= TURBULENT_END),
        "Turbulent (Mar-May 2025)",
        "Calm regime",
    )
    return ev


def filter_oos_regime(ev: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Filter OOS dataframe by regime label and recompute cumulative QLIKE within slice."""
    if regime == "Turbulent (Mar-May 2025)":
        sub = ev[ev["Regime"] == "Turbulent (Mar-May 2025)"].copy()
    elif regime == "Calm regime":
        sub = ev[ev["Regime"] == "Calm regime"].copy()
    else:
        sub = ev.copy()
    sub["GARCH_CumQLIKE"] = sub["GARCH_QLIKE"].cumsum()
    sub["GJR_CumQLIKE"] = sub["GJR_QLIKE"].cumsum()
    return sub


def compute_oos_summary(ev: pd.DataFrame) -> dict[str, Any]:
    """Compute core KPIs from an OOS evaluation slice."""
    garch_qlike = float(ev["GARCH_QLIKE"].mean())
    gjr_qlike = float(ev["GJR_QLIKE"].mean())
    garch_mse = float(ev["GARCH_MSE"].mean())
    gjr_mse = float(ev["GJR_MSE"].mean())

    qlike_improv_pct = (garch_qlike - gjr_qlike) / abs(garch_qlike) * 100.0 if garch_qlike != 0 else 0.0
    mse_improv_pct = (garch_mse - gjr_mse) / abs(garch_mse) * 100.0 if garch_mse != 0 else 0.0

    top5_garch_mse_share = (
        float(ev["GARCH_MSE"].nlargest(5).sum() / ev["GARCH_MSE"].sum() * 100.0)
        if float(ev["GARCH_MSE"].sum()) > 0
        else 0.0
    )
    top5_gjr_mse_share = (
        float(ev["GJR_MSE"].nlargest(5).sum() / ev["GJR_MSE"].sum() * 100.0)
        if float(ev["GJR_MSE"].sum()) > 0
        else 0.0
    )

    return {
        "n_days": int(len(ev)),
        "garch_qlike": garch_qlike,
        "gjr_qlike": gjr_qlike,
        "qlike_improv_pct": qlike_improv_pct,
        "garch_mse": garch_mse,
        "gjr_mse": gjr_mse,
        "mse_improv_pct": mse_improv_pct,
        "gjr_win_rate_pct": float(ev["GJR_Wins_QLIKE"].mean() * 100.0),
        "garch_conv_pct": float(ev["GARCH_Conv"].mean() * 100.0),
        "gjr_conv_pct": float(ev["GJR_Conv"].mean() * 100.0),
        "top5_garch_mse_share": top5_garch_mse_share,
        "top5_gjr_mse_share": top5_gjr_mse_share,
    }
