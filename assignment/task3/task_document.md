# Task 3 — VaR Estimation & Volatility-Targeted Strategy

## Goal

I will develop a VaR estimation and volatility-targeted strategy workflow in JupyterLab for a quantitative market analyst. Using Task 2’s selected GJR-GARCH(1,1,1) one-step variance forecasts (`GJR_Var`) and aligned S&P 500 percentage returns, the notebooks will compare Normal vs Student-t VaR, 10% vs 15% volatility targets, and daily vs threshold rebalancing to select a cost-aware risk-control configuration.

## Main App

JupyterLab

## Why is this app relevant or important for your domain? (Optional)

JupyterLab supports reproducible risk modelling, VaR validation, dynamic position sizing, turnover accounting and transparent strategy selection for quantitative research.

## Starting input

Task 2 outputs: selected model GJR-GARCH(1,1,1), evaluation CSV `volatility_forecasts_evaluation.csv` (236 OOS days with `GJR_Var`, `Ret_Pct`, losses) and the unchanged price file `sp500_ohlcv_2024_2025.csv`. VaR distribution, volatility target and rebalancing rule are still undecided.

## Chain vision

The frozen VaR specification and volatility-targeted rebalancing config will feed later out-of-sample validation, statistical risk tests and robustness analysis on the untouched holdout window.

## Expertise 1 of 3: What

- Convert Task 2 daily variance forecasts into annualized volatility and one-day-ahead VaR under Normal and Student-t assumptions (95% and 99%).
- Size portfolio exposure to 10% and 15% annualized volatility targets with a 100% exposure cap (no leverage).
- Implement daily and threshold-based rebalancing (`|Δw| ≥ 0.10`), measuring actual turnover and 10 bps transaction costs.
- Select the configuration on the development window using VaR violations, quantile loss, realized volatility, variance reduction and net performance.

## Expertise 2 of 3: Why

These steps require risk expertise to judge fat tails, conditional volatility scaling, look-ahead-free VaR alignment and the trade-off between risk reduction, market participation and trading costs.

## Expertise 3 of 3: Novice

A novice may assume Normal returns, size positions with future volatility, or compute turnover from theoretical targets instead of actual holdings. An experienced analyst compares distributions on the development sample, enforces pre-return forecast alignment, applies realistic exposure and cost constraints, then freezes one config before touching the holdout.

## Anticipated judgment calls

| Decision | Options and trade-offs |
| --- | --- |
| VaR distribution | Compare Normal vs Student-t VaR using development-period quantile loss and violation rates; Student-t captures fat tails at the cost of estimating degrees of freedom. |
| Volatility target | Compare 10% vs 15% annualized targets under a 100% exposure cap; lower target cuts risk and participation, higher target keeps more market exposure. |
| Rebalancing | Compare daily rebalancing vs threshold rebalancing (`|Δw| ≥ 0.10`); daily is more responsive but raises turnover and 10 bps costs. |

**Selection rule:** prefer threshold rebalancing when it preserves at least 90% of the daily method’s positive variance reduction at lower transaction costs. Freeze all choices on the development window only.

**Executed selection (development only):** Student-t VaR (`nu = 8.2391`), 10% volatility target, threshold rebalancing; holdout starts after `2025-08-28`.

## Workflow 1 of 4: Phases

1. Load Task 2 forecasts and returns; split the 236 OOS days into development (~70%) and holdout (~30%); estimate Normal and Student-t VaR at 95%/99%.
2. Build volatility-targeted weights for 10% and 15% targets with max exposure 100%; run daily and threshold rebalancing with 10 bps costs.
3. Compare configurations on the development window; select VaR distribution, target volatility and rebalancing rule; export strategy metrics CSV and frozen JSON config.

## Workflow 2 of 4: Rising complexity

The workflow moves from forecast-aligned VaR estimation to dynamic exposure sizing, competing rebalancing rules with realistic costs, then rule-based selection and freeze for later validation.

## Workflow 3 of 4: Constraints and decisions

- Use only information available before return `r_t` (Task 2 `GJR_Var` for day `t`).
- Estimate Student-t degrees of freedom once on the development sample; never retune on holdout.
- Cap portfolio weight at 100%; apply 10 bps cost on actual traded notional; measure turnover from actual weight changes.
- Select and freeze parameters on development data only; leave holdout untouched for a later validation task.
- Keep raw Task 2 input CSVs unchanged; write new derived files only.

## Workflow 4 of 4: Changes to your files

Task 2 inputs remain unchanged. Phase 1–3 are delivered as six CSV-chained notebooks (~50–60 code lines each, imports+constants in one setup cell) plus intermediate CSVs, a final evaluation CSV and a frozen strategy JSON.

## Your input files

### Item 1

- **File type:** `.csv`
- **Filename:** `volatility_forecasts_evaluation.csv`
- **Description:** Task 2 OOS forecasts with `Date`, `Ret_Pct`, `GJR_Var`, convergence flags and QLIKE/MSE losses (236 days).

### Item 2

- **File type:** `.csv`
- **Filename:** `sp500_ohlcv_2024_2025.csv`
- **Description:** Unchanged S&P 500 daily OHLCV prices (`2024-01-02` to `2025-12-09`, CC0 Public Domain).

## Your final output files

### Item 1

- **File type:** `.ipynb`
- **Filename:** `part1_panel_and_nu.ipynb`, `part1_var_and_diagnostics.ipynb`, `part2_weights_and_daily.ipynb`, `part2_threshold_combine_check.ipynb`, `part3_select_and_score.ipynb`, `part3_freeze_and_export.ipynb`
- **Description:** Executed consolidated notebooks for VaR, vol targeting/rebalancing and selection/export (~50–60 code lines each).

### Item 2

- **File type:** `.csv`
- **Filename:** `var_strategy_evaluation.csv`
- **Description:** Combined VaR estimates, violation flags, portfolio weights, turnover, costs, net returns and evaluation metrics.

### Item 3

- **File type:** `.json`
- **Filename:** `selected_strategy_config.json`
- **Description:** Frozen volatility model, VaR distribution, target volatility, exposure limit and rebalancing configuration.

---

## Core Python Libraries (Reference)

| Library | Purpose |
| --- | --- |
| `pandas` | Load Task 2 forecasts, align series, export strategy CSVs |
| `numpy` | Annualized volatility, VaR quantiles, turnover and metric calculations |
| `scipy` | Normal and Student-t critical values / degrees-of-freedom helpers |
| `matplotlib` | VaR breach, exposure and cumulative net-return visualization |
