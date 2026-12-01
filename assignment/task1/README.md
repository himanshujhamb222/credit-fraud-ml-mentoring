# Task 1: Historical Market Data Analysis

Quantitative Trading and Analytics assignment (Task 1).  
Validates S&P 500 OHLCV data in JupyterLab.  
Computes returns, moving averages, and rolling volatility.

## Data Source & Provenance

- **Index:** S&P 500 daily OHLCV prices.
- **Origin:** [PyTorch BoTorch `sap500.csv`](https://github.com/meta-pytorch/botorch/blob/main/tutorials/data/sap500.csv).
- **Raw file:** [Direct CSV download](https://raw.githubusercontent.com/meta-pytorch/botorch/main/tutorials/data/sap500.csv).
- **License:** CC0 1.0 Public Domain.
- **Slice:** `2024-01-02` to `2025-12-09` (487 trading days).
- **Columns:** `Date`, `Open`, `High`, `Low`, `Close`, `Volume`.
- **Integrity:** Original `sp500_ohlcv_2024_2025.csv` stays completely unchanged.

## Files

| File | Role |
|------|------|
| `sp500_ohlcv_2024_2025.csv` | Raw input S&P 500 dataset |
| `task1_starter.ipynb` | Starter notebook with section prompts |
| `task1_market_analysis.ipynb` | Completed executed analysis notebook |
| `processed_market_data.csv` | Validated data with computed indicators |
| `task document.txt` | Assignment brief and task specs |

## Methodology & Judgment Calls

- **Validation:** Sort chronologically; drop nulls and duplicates.  
  Keep genuine weekend and holiday calendar gaps.  
  Never forward-fill or invent artificial prices.
- **Returns:** Compute daily percentage return via `pct_change()`.
- **Trends:** Compare `MA_20` (~1m) vs. `MA_50` (~2.5m).  
  Balances responsiveness against short-term price noise.
- **Volatility:** Compute 20-day return std times $\sqrt{252}$.  
  Captures risk shifts with stable estimates.
- **No look-ahead:** Use strictly trailing rolling windows.  
  Leave initial warm-up `NaN` rows unbackfilled.

## Key Results

- **Coverage:** 487 trading days; zero missing values.
- **Performance:** `4,742.83` to `6,840.51` (`+44.23%` total).
- **Peak close:** `6,890.89` on `2025-10-28`.
- **Major crossover:** `MA_20` below `MA_50` (`2025-03-07`–`2025-05-14`).
- **Volatility:** Median `12.35%`; low `5.45%`; peak `51.12%`.
- **Extreme days:** `-5.97%` (`2025-04-04`); `+9.52%` (`2025-04-09`).

## How to Run

Install `pandas`, `numpy`, `matplotlib`, and `jupyterlab`.

```bash
cd assignment
jupyter lab task1_market_analysis.ipynb
```

Run all cells top-to-bottom to regenerate outputs.

## Project Chain

1. **Task 1 (This folder):** Data & technical indicators.
2. **Task 2:** Strategy design and backtesting.
3. **Task 3:** Portfolio risk and performance analytics.
4. **Task 4:** Strategy optimization and robustness checks.
