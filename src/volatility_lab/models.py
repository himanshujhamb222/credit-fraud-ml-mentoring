"""Pure-NumPy econometric math and interactive demo engines for Volatility Forecasting."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GarchStepResult:
    omega: float
    alpha: float
    beta: float
    prev_return: float
    prev_var: float
    next_var: float
    next_daily_vol: float
    next_ann_vol: float
    persistence: float
    is_stationary: bool
    long_run_ann_vol: float | None
    half_life_days: float | None


@dataclass(frozen=True)
class GjrStepResult:
    omega: float
    alpha: float
    gamma: float
    beta: float
    prev_return: float
    prev_var: float
    is_negative: bool
    effective_shock_weight: float
    next_var: float
    next_daily_vol: float
    next_ann_vol: float
    persistence: float
    is_stationary: bool


@dataclass(frozen=True)
class LossPointResult:
    forecast_var: float
    realized_return: float
    realized_var: float
    qlike: float
    mse: float
    ratio: float


def scaling_diagnostics(ret_pct: pd.Series) -> pd.DataFrame:
    """Compare raw decimal returns vs 100x percentage returns for MLE numerical stability."""
    clean_pct = ret_pct.dropna().to_numpy(dtype=float)
    clean_dec = clean_pct / 100.0
    var_pct = float(np.var(clean_pct, ddof=1))
    var_dec = float(np.var(clean_dec, ddof=1))
    return pd.DataFrame(
        [
            {
                "Scale": "Decimal (r_t)",
                "Typical |r_t|": f"{np.mean(np.abs(clean_dec)):.5f}",
                "Sample variance": f"{var_dec:.7f}",
                "Approx omega": f"{0.05 * var_dec:.2e}",
                "MLE optimizer risk": "High (gradients near 1e-6 underflow)",
            },
            {
                "Scale": "Percentage (100 * r_t)",
                "Typical |r_t|": f"{np.mean(np.abs(clean_pct)):.3f}%",
                "Sample variance": f"{var_pct:.4f}",
                "Approx omega": f"{0.05 * var_pct:.4f}",
                "MLE optimizer risk": "Low (well-conditioned near O(1))",
            },
        ]
    )


def garch_one_step(
    *,
    omega: float,
    alpha: float,
    beta: float,
    prev_return: float,
    prev_var: float,
) -> GarchStepResult:
    """Exact 1-step-ahead GARCH(1,1) variance forecast and stationarity diagnostics."""
    next_var = max(1e-9, omega + alpha * (prev_return**2) + beta * prev_var)
    persistence = alpha + beta
    is_stationary = persistence < 1.0
    if is_stationary:
        long_run_var = omega / (1.0 - persistence)
        long_run_ann_vol: float | None = math.sqrt(long_run_var * 252.0)
        half_life_days: float | None = (
            math.log(0.5) / math.log(persistence) if persistence > 0 else 0.0
        )
    else:
        long_run_ann_vol = None
        half_life_days = None
    return GarchStepResult(
        omega=omega,
        alpha=alpha,
        beta=beta,
        prev_return=prev_return,
        prev_var=prev_var,
        next_var=next_var,
        next_daily_vol=math.sqrt(next_var),
        next_ann_vol=math.sqrt(next_var * 252.0),
        persistence=persistence,
        is_stationary=is_stationary,
        long_run_ann_vol=long_run_ann_vol,
        half_life_days=half_life_days,
    )


def garch_impulse_response(
    *,
    omega: float,
    alpha: float,
    beta: float,
    shock_return: float,
    prev_var: float,
    horizon: int = 30,
) -> pd.DataFrame:
    """Multi-day annualized volatility decay after a single shock day (expected future shocks = E[sigma^2])."""
    step1 = garch_one_step(
        omega=omega,
        alpha=alpha,
        beta=beta,
        prev_return=shock_return,
        prev_var=prev_var,
    )
    persistence = alpha + beta
    rows = [{"Day": 0, "Annualized Vol (%)": math.sqrt(prev_var * 252.0)}]
    var_h = step1.next_var
    rows.append({"Day": 1, "Annualized Vol (%)": math.sqrt(var_h * 252.0)})
    for h in range(2, horizon + 1):
        var_h = max(1e-9, omega + persistence * var_h)
        rows.append({"Day": h, "Annualized Vol (%)": math.sqrt(var_h * 252.0)})
    return pd.DataFrame(rows)


def gjr_one_step(
    *,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
    prev_return: float,
    prev_var: float,
) -> GjrStepResult:
    """Exact 1-step-ahead GJR-GARCH(1,1,1) variance forecast with negative-shock indicator."""
    is_neg = prev_return < 0.0
    eff_weight = alpha + (gamma if is_neg else 0.0)
    next_var = max(1e-9, omega + eff_weight * (prev_return**2) + beta * prev_var)
    persistence = alpha + 0.5 * gamma + beta
    return GjrStepResult(
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        prev_return=prev_return,
        prev_var=prev_var,
        is_negative=is_neg,
        effective_shock_weight=eff_weight,
        next_var=next_var,
        next_daily_vol=math.sqrt(next_var),
        next_ann_vol=math.sqrt(next_var * 252.0),
        persistence=persistence,
        is_stationary=persistence < 1.0,
    )


def news_impact_curves(
    *,
    omega: float,
    alpha_garch: float,
    beta_garch: float,
    alpha_gjr: float,
    gamma_gjr: float,
    beta_gjr: float,
    prev_var: float,
) -> pd.DataFrame:
    """Generate News Impact Curves comparing symmetric GARCH(1,1) vs asymmetric GJR-GARCH(1,1,1)."""
    shocks = np.linspace(-10.0, 10.0, 101)
    rows: list[dict[str, float | str]] = []
    for r in shocks:
        g = garch_one_step(
            omega=omega,
            alpha=alpha_garch,
            beta=beta_garch,
            prev_return=float(r),
            prev_var=prev_var,
        )
        j = gjr_one_step(
            omega=omega,
            alpha=alpha_gjr,
            gamma=gamma_gjr,
            beta=beta_gjr,
            prev_return=float(r),
            prev_var=prev_var,
        )
        rows.append({"Shock (%)": float(r), "Model": "GARCH(1,1) — Symmetric", "Annualized Vol (%)": g.next_ann_vol})
        rows.append({"Shock (%)": float(r), "Model": "GJR-GARCH(1,1,1) — Asymmetric", "Annualized Vol (%)": j.next_ann_vol})
    return pd.DataFrame(rows)


def rolling_window_frame(returns_df: pd.DataFrame, *, target_idx: int, window: int = 250) -> pd.DataFrame:
    """Label every return date relative to a strictly trailing 250-day window predicting target_idx."""
    valid = returns_df.dropna(subset=["Ret_Pct"]).reset_index(drop=True)
    target_idx = max(window, min(len(valid) - 1, target_idx))
    start_idx = target_idx - window
    roles = []
    for i in range(len(valid)):
        if start_idx <= i < target_idx:
            roles.append("Training window [t-250, t-1]")
        elif i == target_idx:
            roles.append("Forecast target day t")
        elif i < start_idx:
            roles.append("Expired history")
        else:
            roles.append("Unseen future (blocked)")
    out = valid[["Date", "Ret_Pct", "Realized_Var"]].copy()
    out["Role"] = roles
    return out


def window_tradeoff_table() -> pd.DataFrame:
    """Compact trade-off summary for estimation window length W."""
    return pd.DataFrame(
        [
            {
                "Window (W)": "60 days (~3 mo)",
                "Regime speed": "Very fast",
                "MLE stability": "Noisy; frequent non-convergence",
                "Verdict": "Too short for 4 GJR params",
            },
            {
                "Window (W)": "250 days (~1 yr)",
                "Regime speed": "Balanced adaptation",
                "MLE stability": "100% convergence on S&P 500",
                "Verdict": "Selected benchmark",
            },
            {
                "Window (W)": "500+ days (~2+ yr)",
                "Regime speed": "Sluggish after regime shifts",
                "MLE stability": "Very stable parameters",
                "Verdict": "Blends stale calm into storms",
            },
        ]
    )


def compute_loss_point(*, forecast_var: float, realized_return: float) -> LossPointResult:
    """Compute single-day QLIKE and MSE for a variance forecast vs squared-return proxy."""
    fvar = max(1e-6, float(forecast_var))
    rv = float(realized_return) ** 2
    qlike = math.log(fvar) + rv / fvar
    mse = (rv - fvar) ** 2
    return LossPointResult(
        forecast_var=fvar,
        realized_return=float(realized_return),
        realized_var=rv,
        qlike=qlike,
        mse=mse,
        ratio=rv / fvar,
    )


def compute_loss_curves(*, realized_return: float) -> pd.DataFrame:
    """Build QLIKE and MSE loss curves as a function of forecast variance relative to RV."""
    rv = max(0.05, float(realized_return) ** 2)
    grid = np.linspace(max(0.15, rv * 0.15), max(rv * 3.0, 4.0), 120)
    qlike_vals = np.log(grid) + rv / grid
    qlike_excess = qlike_vals - (math.log(rv) + 1.0)
    mse_vals = (rv - grid) ** 2
    mse_norm = mse_vals / max(1e-9, float(np.max(mse_vals))) * max(1.0, float(np.percentile(qlike_excess, 85)))
    return pd.DataFrame(
        {
            "Forecast Variance": grid,
            "Excess QLIKE": qlike_excess,
            "Raw QLIKE": qlike_vals,
            "MSE": mse_vals,
            "Scaled MSE": mse_norm,
        }
    )


def compute_var_and_vol_target(
    *,
    forecast_var: float,
    portfolio_value: float = 1_000_000.0,
    target_ann_vol_pct: float = 15.0,
    z_alpha: float = 1.645,
) -> dict[str, float]:
    """Compute downstream 1-day 95% Value-at-Risk and volatility-targeted position weight."""
    daily_vol_pct = math.sqrt(max(1e-9, forecast_var))
    ann_vol_pct = math.sqrt(max(1e-9, forecast_var) * 252.0)
    var_pct = z_alpha * daily_vol_pct
    var_dollars = portfolio_value * (var_pct / 100.0)
    raw_weight = target_ann_vol_pct / ann_vol_pct
    capped_weight = min(1.5, raw_weight)
    return {
        "daily_vol_pct": daily_vol_pct,
        "ann_vol_pct": ann_vol_pct,
        "var_pct": var_pct,
        "var_dollars": var_dollars,
        "raw_weight": raw_weight,
        "capped_weight": capped_weight,
    }
