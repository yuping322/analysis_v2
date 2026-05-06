
import numpy as np
import pandas as pd
from datetime import datetime

def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        elif isinstance(a, pd.Series) or isinstance(b, np.ndarray):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result

def downside_risk(close, window=20):
    returns = safe_divide(close, close.shift(1))
    print("returns =", returns.head())
    with np.errstate(divide='ignore', invalid='ignore'):
        log_returns = np.log(returns)
    print("log_returns =", log_returns.head())
    log_returns = pd.Series(log_returns, index=close.index)

    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()

    return log_returns.rolling(window=window).apply(_downside_std, raw=False) * np.sqrt(252)

np.random.seed(42)
dates = pd.date_range(start='2023-01-01', periods=100)
base = 100
close = pd.Series(base * np.cumprod(1 + np.random.normal(0, 0.01, 100)), index=dates)
dr = downside_risk(close, window=20)
print("dr =", dr)
print("dr has nan?", dr.isna().any())
print("dr has inf?", np.isinf(dr).any())
