---
name: clean-python-coding
description: Writes simple, readable Python and Jupyter notebook code using one operation per line, modular single-responsibility functions, named constants, type hints, and concise docstrings. Use when writing, refactoring, or reviewing Python scripts, data pipelines, or .ipynb notebooks.
---

# Clean Python & Notebook Coding Standards

Write Python and Jupyter notebook code that is immediately scannable, easy to debug, and built from small reusable functions.

## Core Rules

1. **One operation per line:**
   - Never chain multiple DataFrame or method calls on a single line.
   - Put one import per line (`import numpy as np`, then `import pandas as pd`).
   - Avoid multi-variable packed assignments (`W, rows = 250, []`).
   - Extract intermediate steps into clearly named variables before passing them to the next call.
2. **Modular functions (SRP & DRY):**
   - Wrap every logical step (load, clean, transform, model, evaluate, plot, save) in a focused function.
   - Do not duplicate logic across variants (e.g., pass `asymmetric_order=0` vs. `1` to one shared helper).
   - Keep functions pure: pass inputs as arguments and return new values instead of mutating globals.
   - Add Python type hints and a concise one-line docstring to every function.
3. **Named constants over magic numbers:**
   - Define paths, window sizes, annualization factors, and thresholds in `UPPER_SNAKE_CASE` at the top.
4. **Simple, explicit control flow:**
   - Prefer clear `for` loops and named dictionaries/DataFrames over dense nested comprehensions or inline lambdas.
   - Round only numeric columns explicitly to avoid dtype warnings on datetime columns.
5. **Immutable raw inputs:**
   - Never overwrite raw input datasets; write derived results to separate output files.

## Good vs. Bad Examples

### Data Preparation (One Operation Per Line)

**Bad (chained one-liner):**
```python
import numpy as np, pandas as pd

df = pd.read_csv("prices.csv", parse_dates=["Date"]).sort_values("Date").drop_duplicates("Date").dropna(subset=["Close"])
ret = df.assign(Ret_Pct=df["Close"].pct_change() * 100).dropna(subset=["Ret_Pct"]).reset_index(drop=True)
```

**Good (modular, one step per line):**
```python
import pandas as pd

INPUT_CSV_PATH = "prices.csv"


def load_and_clean_prices(csv_path: str) -> pd.DataFrame:
    """Load price data and enforce chronological integrity."""
    raw_df = pd.read_csv(csv_path)
    raw_df["Date"] = pd.to_datetime(raw_df["Date"])
    sorted_df = raw_df.sort_values("Date")
    deduped_df = sorted_df.drop_duplicates(subset=["Date"])
    cleaned_df = deduped_df.dropna(subset=["Close"])
    final_df = cleaned_df.reset_index(drop=True)
    return final_df


def compute_percentage_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily percentage returns while preserving calendar gaps."""
    working_df = price_df.copy()
    decimal_returns = working_df["Close"].pct_change()
    percent_returns = decimal_returns * 100.0
    working_df["Ret_Pct"] = percent_returns
    valid_df = working_df.dropna(subset=["Ret_Pct"])
    returns_df = valid_df.reset_index(drop=True)
    return returns_df
```

### Shared Helper Instead of Duplicated Calls (DRY)

**Bad (duplicated inline calls + packed list literal):**
```python
W, rows = 250, []
for i in range(W, len(ret)):
    g = arch_model(ret["Ret_Pct"].iloc[i-W:i], vol="Garch", p=1, o=0, q=1).fit(disp="off")
    j = arch_model(ret["Ret_Pct"].iloc[i-W:i], vol="Garch", p=1, o=1, q=1).fit(disp="off")
    rows.append([ret["Date"].iloc[i], g.forecast(horizon=1).variance.iloc[-1, 0], j.forecast(horizon=1).variance.iloc[-1, 0]])
```

**Good (parameterized helper + explicit variables):**
```python
ROLLING_WINDOW = 250
SYMMETRIC_ORDER = 0
ASYMMETRIC_ORDER = 1


def fit_and_forecast_one_step(
    return_window: pd.Series,
    asymmetric_order: int,
) -> float:
    """Fit a GARCH-family model and return the 1-step variance forecast."""
    model = arch_model(
        return_window,
        vol="Garch",
        p=1,
        o=asymmetric_order,
        q=1,
        mean="Zero",
        rescale=False,
    )
    fitted_model = model.fit(disp="off")
    forecast_result = fitted_model.forecast(horizon=1)
    variance_table = forecast_result.variance
    next_day_variance = float(variance_table.iloc[-1, 0])
    return next_day_variance
```

### Plotting (Separate Data Prep from Rendering)

**Bad (inline `.assign().plot()`):**
```python
res.assign(Vol=np.sqrt(res["Var"] * 252)).plot(x="Date", y="Vol", ax=ax1, grid=True)
```

**Good (dedicated math + plotting helpers):**
```python
TRADING_DAYS_PER_YEAR = 252


def annualize_volatility(daily_var: pd.Series, trading_days: int) -> pd.Series:
    """Convert daily percentage variance into annualized volatility (%)."""
    annual_var = daily_var * trading_days
    annual_vol = np.sqrt(annual_var)
    return annual_vol


def plot_volatility_panel(
    ax: plt.Axes,
    dates: pd.Series,
    annual_vol: pd.Series,
) -> None:
    """Plot annualized volatility forecast series on a Matplotlib axis."""
    ax.plot(dates, annual_vol, label="Annualized Vol (%)")
    ax.set_ylabel("Annualized Vol (%)")
    ax.grid(True)
    ax.legend()
```

## Jupyter Notebook Layout

Organize every `.ipynb` notebook into clean, predictable blocks:

1. **Title & metadata cell:** Scope, input file(s), and output file(s).
2. **Imports & constants cell:** One import per line, followed by `UPPER_SNAKE_CASE` constants.
3. **Section pairs (Markdown → Definitions → Execution):**
   - Short markdown header (1–2 sentences + equation/legend if mathematical).
   - Code cell defining pure, single-responsibility helper functions.
   - Short execution cell calling those functions and printing/previewing results.
4. **Chained stages:** For multi-stage analyses (e.g., data/modeling → evaluation/plotting → analytical diagnostics), split into separate notebooks connected by exported CSV artifacts so each stage runs independently.

## Pre-Delivery Checklist

- [ ] Every line performs at most one logical operation (no chained pipelines or multi-imports).
- [ ] All repeated logic lives in parameterized helper functions with type hints and docstrings.
- [ ] Constants are named at the top; raw input files remain untouched.
- [ ] Scripts or notebooks execute top-to-bottom with zero errors and zero stderr warnings.
