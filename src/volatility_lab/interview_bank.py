"""Concise interview Q&A bank for the Adaptive Volatility Forecasting lab."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VolatilityQA:
    topic: str
    q_type: str  # Conceptual | Mathematical | Numerical | Scenario
    question: str
    answer: str
    key_point: str


CORE_QA_BY_TOPIC: dict[str, list[VolatilityQA]] = {
    "Returns": [
        VolatilityQA(
            topic="Returns",
            q_type="Conceptual",
            question="Why do we model daily percentage returns instead of raw S&P 500 prices?",
            answer=(
                "Raw prices drift upward and are non-stationary, whereas returns are roughly stationary "
                "and scale-free across index levels."
            ),
            key_point="GARCH requires stationary shocks, not trending prices.",
        ),
        VolatilityQA(
            topic="Returns",
            q_type="Mathematical",
            question="Why multiply decimal returns by 100 before fitting GARCH with MLE?",
            answer=(
                r"Decimal variances sit around $10^{-4}$, making $\omega \approx 10^{-6}$ where "
                r"numerical gradients underflow. Scaling by 100 moves variance to $\mathcal{O}(1)$."
            ),
            key_point="100x return scaling prevents flat MLE gradients and convergence failures.",
        ),
        VolatilityQA(
            topic="Returns",
            q_type="Numerical",
            question="If S&P 500 drops from 5396.52 to 5074.08, what are r_t and squared proxy RV_t?",
            answer=(
                r"$r_t = 100 \times (5074.08 - 5396.52)/5396.52 = -5.975\%$, so "
                r"$RV_t = r_t^2 = 35.70$ (daily variance units)."
            ),
            key_point="Squaring a -6% crash produces a 36-unit variance shock.",
        ),
        VolatilityQA(
            topic="Returns",
            q_type="Scenario",
            question="Why must we NOT forward-fill weekends or market holidays in price data?",
            answer=(
                "Forward-filling inserts artificial 0% returns on closed days, artificially suppressing "
                "estimated volatility and distorting lag timing."
            ),
            key_point="Keep genuine trading calendars intact; never invent fake zero-return days.",
        ),
    ],
    "GARCH": [
        VolatilityQA(
            topic="GARCH",
            q_type="Conceptual",
            question="What market phenomenon does GARCH(1,1) capture in plain English?",
            answer=(
                "Volatility clustering: calm periods tend to stay calm and stormy periods tend to stay stormy, "
                "before slowly mean-reverting."
            ),
            key_point="Today's shock feeds tomorrow's risk; yesterday's risk decays gradually.",
        ),
        VolatilityQA(
            topic="GARCH",
            q_type="Mathematical",
            question="What happens if alpha + beta >= 1 in GARCH(1,1)?",
            answer=(
                r"The unconditional variance $\bar{\sigma}^2 = \omega/(1-\alpha-\beta)$ explodes "
                r"and shocks never decay (integrated or explosive volatility)."
            ),
            key_point="Covariance stationarity strictly requires alpha + beta < 1.",
        ),
        VolatilityQA(
            topic="GARCH",
            q_type="Numerical",
            question="With alpha = 0.10, beta = 0.85, omega = 0.05, prev var = 1.0, shock = -4%, what is next variance?",
            answer=(
                r"$\hat{\sigma}_t^2 = 0.05 + 0.10(-4)^2 + 0.85(1.0) = 0.05 + 1.60 + 0.85 = 2.50$ "
                r"(annualized vol $= \sqrt{252 \times 2.50} \approx 25.1\%$). Notice $+4\%$ gives the exact same answer."
            ),
            key_point="Squaring r_{t-1} makes GARCH(1,1) blind to shock sign.",
        ),
        VolatilityQA(
            topic="GARCH",
            q_type="Scenario",
            question="Why did GARCH(1,1) jump to 74.95% annualized vol right after the +9.52% rally on 2025-04-09?",
            answer=(
                "Because GARCH only sees r_{t-1}^2 = 90.54, treating a massive relief rally identically "
                "to a -9.52% market crash."
            ),
            key_point="Symmetric GARCH over-reacts to big positive rebound days.",
        ),
    ],
    "GJR-GARCH": [
        VolatilityQA(
            topic="GJR-GARCH",
            q_type="Conceptual",
            question="What is the 'leverage effect' in equity volatility?",
            answer=(
                "When stock prices fall, firm debt-to-equity leverage rises and investor panic spikes, "
                "causing future volatility to jump more than after an equal-sized rally."
            ),
            key_point="Bad news inflates equity risk far more than good news.",
        ),
        VolatilityQA(
            topic="GJR-GARCH",
            q_type="Mathematical",
            question="How does GJR-GARCH(1,1,1) modify GARCH(1,1) and its stationarity condition?",
            answer=(
                r"It adds $\gamma\,\mathbb{I}(r_{t-1}<0)\,r_{t-1}^2$. Since negative shocks occur about half "
                r"the time, stationarity becomes $\alpha + \frac{1}{2}\gamma + \beta < 1$."
            ),
            key_point="Negative shocks get weight (alpha + gamma); positive shocks get only alpha.",
        ),
        VolatilityQA(
            topic="GJR-GARCH",
            q_type="Numerical",
            question="With alpha=0.02, gamma=0.16, beta=0.84, omega=0.05, prev_var=1.0, compare -5% vs +5%.",
            answer=(
                r"For $-5\%$: $0.05 + (0.02+0.16)(25) + 0.84 = 5.39$ ($36.9\%$ ann.). "
                r"For $+5\%$: $0.05 + 0.02(25) + 0.84 = 1.39$ ($18.7\%$ ann.)."
            ),
            key_point="Same magnitude shock, nearly 2x higher annualized vol when negative.",
        ),
        VolatilityQA(
            topic="GJR-GARCH",
            q_type="Scenario",
            question="When could GJR-GARCH underperform symmetric GARCH(1,1)?",
            answer=(
                "On tiny samples where estimating the extra parameter gamma adds estimation variance, "
                "or in FX/commodity markets without a negative-return leverage effect."
            ),
            key_point="Asymmetry is strong in equities, but always verify out-of-sample.",
        ),
    ],
    "Rolling": [
        VolatilityQA(
            topic="Rolling",
            q_type="Conceptual",
            question="Why use a rolling 250-day window instead of fitting once on the full 2-year dataset?",
            answer=(
                "Fitting on the full dataset leaks future turbulence into earlier forecasts (look-ahead bias) "
                "and freezes parameters when regimes shift."
            ),
            key_point="Rolling trailing windows prevent leakage and adapt to regime changes.",
        ),
        VolatilityQA(
            topic="Rolling",
            q_type="Mathematical",
            question="What is the exact index alignment for a leakage-free 1-step-ahead forecast on day t?",
            answer=(
                r"Fit exclusively on $\mathcal{W}_t = \{r_{t-250}, \dots, r_{t-1}\}$, produce "
                r"$\hat{\sigma}_t^2 = \mathbb{E}[r_t^2 \mid \mathcal{F}_{t-1}]$, then score against unseen $r_t^2$."
            ),
            key_point="Day t's return can never touch day t's fit.",
        ),
        VolatilityQA(
            topic="Rolling",
            q_type="Numerical",
            question="With 487 price rows and a 250-day trailing window, why do we get 236 OOS forecasts?",
            answer=(
                "Computing daily returns drops the first price row (486 returns). "
                "Reserving 250 returns for the first window leaves 486 - 250 = 236 unseen OOS days."
            ),
            key_point="487 prices -> 486 returns -> 486 - 250 = 236 OOS forecasts.",
        ),
        VolatilityQA(
            topic="Rolling",
            q_type="Scenario",
            question="Why must we log convergence_flag == 0 on every rolling refit?",
            answer=(
                "Silent MLE failures can emit extreme or frozen variances on a few dates, "
                "corrupting downstream VaR and QLIKE averages."
            ),
            key_point="100% convergence verifies every forecast came from a valid optimum.",
        ),
    ],
    "Evaluation": [
        VolatilityQA(
            topic="Evaluation",
            q_type="Conceptual",
            question="Why is QLIKE preferred over MSE when evaluating volatility forecasts with r_t^2?",
            answer=(
                "Because r_t^2 is a noisy proxy: MSE squares huge outlier errors so 5 shock days dominate 90%+ "
                "of the score, whereas QLIKE evaluates proportional error consistently (Patton 2011)."
            ),
            key_point="QLIKE is scale-consistent and robust; MSE is dominated by isolated spikes.",
        ),
        VolatilityQA(
            topic="Evaluation",
            q_type="Mathematical",
            question="Prove that QLIKE is minimized when forecast variance equals realized variance.",
            answer=(
                r"Differentiate $L(h) = \ln h + RV/h$: $L'(h) = 1/h - RV/h^2 = 0 \implies h^* = RV$, "
                r"with $L''(RV) = 1/RV^2 > 0$ (strict global minimum)."
            ),
            key_point="QLIKE is a strictly consistent loss function for conditional variance.",
        ),
        VolatilityQA(
            topic="Evaluation",
            q_type="Numerical",
            question="If RV = 10, compare QLIKE for under-forecasting (h = 2) vs over-forecasting (h = 20).",
            answer=(
                r"Under-forecast ($h=2$): $\ln(2)+10/2 = 5.69$. Over-forecast ($h=20$): "
                r"$\ln(20)+10/20 = 3.50$. Under-predicting risk hurts much more!"
            ),
            key_point="QLIKE asymmetrically punishes dangerous risk under-estimation.",
        ),
        VolatilityQA(
            topic="Evaluation",
            q_type="Scenario",
            question="How did GJR-GARCH perform against GARCH(1,1) on the 2025 S&P 500 OOS period?",
            answer=(
                "GJR-GARCH won decisively on both metrics: mean QLIKE dropped 12.25% (0.8806 vs 1.0035, "
                "winning 68.2% of days) and mean MSE dropped 14.12% (37.32 vs 43.46)."
            ),
            key_point="GJR-GARCH beat GARCH in both calm and March-May 2025 turbulent regimes.",
        ),
    ],
}

CROSS_TOPIC_SCENARIOS: list[VolatilityQA] = [
    VolatilityQA(
        topic="Chain & Risk",
        q_type="Scenario",
        question="How does the output CSV plug directly into 1-day 95% Value-at-Risk (VaR)?",
        answer=(
            r"Multiply tomorrow's daily forecast vol $\hat{\sigma}_t = \sqrt{\hat{\sigma}_t^2}$ by "
            r"$z_{0.95} = 1.645$ (or a Student-t quantile) to get expected worst-case daily loss."
        ),
        key_point="Better variance forecasts directly yield fewer VaR exceedances.",
    ),
    VolatilityQA(
        topic="Chain & Risk",
        q_type="Scenario",
        question="How does a volatility-targeted trading strategy use GJR-GARCH forecasts?",
        answer=(
            r"It scales portfolio weight by $w_t = \sigma_{\text{target}} / \hat{\sigma}_{\text{ann},t}$, "
            r"automatically de-risking when April-style volatility spikes hit."
        ),
        key_point="Adaptive vol forecasts keep portfolio risk steady across regimes.",
    ),
    VolatilityQA(
        topic="Novice Traps",
        q_type="Scenario",
        question="A candidate reports 50% lower MSE using an in-sample GARCH fit. What do you flag?",
        answer=(
            "Two red flags: in-sample evaluation leaks future crashes into earlier parameters, "
            "and MSE alone can hinge on a single April 9th spike."
        ),
        key_point="Always demand strictly trailing OOS windows and QLIKE alongside MSE.",
    ),
    VolatilityQA(
        topic="Novice Traps",
        q_type="Scenario",
        question="Why did we use mean='Zero' when fitting daily S&P 500 GARCH models?",
        answer=(
            "Daily expected mean return (~0.04%) is tiny compared to daily std (~1%), so fixing mean='Zero' "
            "removes a noisy nuisance parameter and improves rolling MLE convergence."
        ),
        key_point="Zero-mean is standard econometric practice for daily volatility forecasting.",
    ),
]


def all_volatility_questions() -> list[VolatilityQA]:
    """Return every Q&A item across all lessons plus cross-topic scenarios."""
    out: list[VolatilityQA] = []
    for qas in CORE_QA_BY_TOPIC.values():
        out.extend(qas)
    out.extend(CROSS_TOPIC_SCENARIOS)
    return out
