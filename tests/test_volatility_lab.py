"""Unit tests and headless Streamlit smoke tests for the Volatility Forecasting lab."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
APP = ROOT / "app"
for p in (SRC, APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from volatility_lab.data import (
    compute_oos_summary,
    filter_oos_regime,
    load_oos_evaluation,
    load_sp500_returns,
)
from volatility_lab.interview_bank import CORE_QA_BY_TOPIC, all_volatility_questions
from volatility_lab.models import (
    compute_loss_curves,
    compute_loss_point,
    compute_var_and_vol_target,
    garch_impulse_response,
    garch_one_step,
    gjr_one_step,
    news_impact_curves,
    rolling_window_frame,
    scaling_diagnostics,
)


def test_real_task2_data_and_summary() -> None:
    sp500 = load_sp500_returns()
    oos = load_oos_evaluation()
    assert len(sp500) == 487
    assert sp500["Date"].is_monotonic_increasing
    assert len(sp500["Ret_Pct"].dropna()) == 486
    assert len(oos) == 236

    stats = compute_oos_summary(oos)
    assert stats["garch_conv_pct"] == 100.0
    assert stats["gjr_conv_pct"] == 100.0
    assert stats["gjr_qlike"] < stats["garch_qlike"]
    assert stats["gjr_mse"] < stats["garch_mse"]
    assert stats["qlike_improv_pct"] > 10.0
    assert stats["gjr_win_rate_pct"] > 65.0
    assert stats["top5_gjr_mse_share"] > 85.0

    storm = filter_oos_regime(oos, "Turbulent (Mar-May 2025)")
    calm = filter_oos_regime(oos, "Calm regime")
    assert len(storm) + len(calm) == len(oos)

    diag = scaling_diagnostics(sp500["Ret_Pct"])
    assert len(diag) == 2


def test_garch_symmetry_and_gjr_asymmetry() -> None:
    g_neg = garch_one_step(omega=0.05, alpha=0.10, beta=0.85, prev_return=-5.0, prev_var=1.0)
    g_pos = garch_one_step(omega=0.05, alpha=0.10, beta=0.85, prev_return=5.0, prev_var=1.0)
    np.testing.assert_allclose(g_neg.next_var, g_pos.next_var, atol=1e-12)
    assert g_neg.is_stationary
    assert g_neg.half_life_days is not None and g_neg.half_life_days > 10.0

    decay = garch_impulse_response(omega=0.05, alpha=0.10, beta=0.85, shock_return=-5.0, prev_var=1.0, horizon=20)
    assert float(decay.iloc[1]["Annualized Vol (%)"]) > float(decay.iloc[-1]["Annualized Vol (%)"])

    j_neg = gjr_one_step(omega=0.05, alpha=0.02, gamma=0.18, beta=0.84, prev_return=-5.0, prev_var=1.0)
    j_pos = gjr_one_step(omega=0.05, alpha=0.02, gamma=0.18, beta=0.84, prev_return=5.0, prev_var=1.0)
    assert j_neg.is_negative is True
    assert j_pos.is_negative is False
    assert j_neg.next_var > j_pos.next_var * 2.5

    nic = news_impact_curves(
        omega=0.05,
        alpha_garch=0.11,
        beta_garch=0.84,
        alpha_gjr=0.02,
        gamma_gjr=0.18,
        beta_gjr=0.84,
        prev_var=1.0,
    )
    assert len(nic) == 202


def test_rolling_window_has_zero_leakage() -> None:
    sp500 = load_sp500_returns()
    frame = rolling_window_frame(sp500, target_idx=300, window=250)
    train_idx = frame.index[frame["Role"] == "Training window [t-250, t-1]"]
    target_idx = frame.index[frame["Role"] == "Forecast target day t"]
    assert len(train_idx) == 250
    assert len(target_idx) == 1
    assert int(train_idx.max()) == int(target_idx[0]) - 1


def test_qlike_optimality_and_downstream_var() -> None:
    # For realized_return = 4.0 -> RV = 16.0; QLIKE minimized at forecast_var == 16.0
    opt = compute_loss_point(forecast_var=16.0, realized_return=4.0)
    under = compute_loss_point(forecast_var=4.0, realized_return=4.0)
    over = compute_loss_point(forecast_var=32.0, realized_return=4.0)
    assert opt.qlike < under.qlike
    assert opt.qlike < over.qlike
    # Under-forecasting by 4x hurts QLIKE more than over-forecasting by 2x
    assert under.qlike > over.qlike
    assert math.isclose(opt.mse, 0.0, abs_tol=1e-12)

    curves = compute_loss_curves(realized_return=3.0)
    assert len(curves) == 120

    risk_calm = compute_var_and_vol_target(forecast_var=0.5, portfolio_value=1_000_000.0, target_ann_vol_pct=15.0)
    risk_storm = compute_var_and_vol_target(forecast_var=14.3, portfolio_value=1_000_000.0, target_ann_vol_pct=15.0)
    assert risk_storm["var_dollars"] > risk_calm["var_dollars"]
    assert risk_storm["capped_weight"] < risk_calm["capped_weight"]

    assert len(CORE_QA_BY_TOPIC) == 5
    assert len(all_volatility_questions()) == 24


def test_streamlit_app_renders_all_seven_volatility_lessons() -> None:
    from streamlit.testing.v1 import AppTest

    from app_pages.volatility_lab import STEPS

    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    at.sidebar.radio(key="nav_page").set_value("Volatility forecasting lab").run()
    assert not at.exception

    for step in STEPS:
        at.sidebar.radio(key="vol_step_radio").set_value(step).run()
        assert not at.exception, f"Streamlit exception on step {step!r}: {at.exception}"
