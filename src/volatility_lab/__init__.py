"""Core data loaders, econometric math, and interview Q&As for the Volatility Forecasting lab."""

from __future__ import annotations

from volatility_lab.data import (
    APRIL_2025_STORY,
    JUDGMENT_CALLS_DF,
    NOVICE_VS_EXPERT_DF,
    TASK_ARTIFACTS_DF,
    compute_oos_summary,
    filter_oos_regime,
    load_oos_evaluation,
    load_sp500_returns,
)
from volatility_lab.interview_bank import (
    CORE_QA_BY_TOPIC,
    CROSS_TOPIC_SCENARIOS,
    VolatilityQA,
    all_volatility_questions,
)
from volatility_lab.models import (
    GarchStepResult,
    GjrStepResult,
    LossPointResult,
    compute_loss_curves,
    compute_loss_point,
    compute_var_and_vol_target,
    garch_impulse_response,
    garch_one_step,
    gjr_one_step,
    news_impact_curves,
    rolling_window_frame,
    scaling_diagnostics,
    window_tradeoff_table,
)

__all__ = [
    "APRIL_2025_STORY",
    "CORE_QA_BY_TOPIC",
    "CROSS_TOPIC_SCENARIOS",
    "GarchStepResult",
    "GjrStepResult",
    "JUDGMENT_CALLS_DF",
    "LossPointResult",
    "NOVICE_VS_EXPERT_DF",
    "TASK_ARTIFACTS_DF",
    "VolatilityQA",
    "all_volatility_questions",
    "compute_loss_curves",
    "compute_loss_point",
    "compute_oos_summary",
    "compute_var_and_vol_target",
    "filter_oos_regime",
    "garch_impulse_response",
    "garch_one_step",
    "gjr_one_step",
    "load_oos_evaluation",
    "load_sp500_returns",
    "news_impact_curves",
    "rolling_window_frame",
    "scaling_diagnostics",
    "window_tradeoff_table",
]
