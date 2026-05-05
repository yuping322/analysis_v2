import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add the project root to sys.path
project_root = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(project_root))

from analysis_v2.core.utils import safe_divide
from analysis_v2.factors.money_flow import PriceVWMARatioFactor
from analysis_v2.factors.technical import VolRatioFactor
from analysis_v2.indicators.indicators import cci, atr

# Test safe_divide
print("Testing safe_divide...")
a = pd.Series([1, 2, 3, np.inf, np.nan])
b = pd.Series([0, 1e-13, 2, 1, 1])
result = safe_divide(a, b)
print(f"a: {a.tolist()}")
print(f"b: {b.tolist()}")
print(f"result: {result.tolist()}")
print()

# Test CCI with zero MAD
print("Testing CCI...")
data = pd.DataFrame({
    "high": [10, 10, 10, 10, 10],
    "low": [9, 9, 9, 9, 9],
    "close": [9.5, 9.5, 9.5, 9.5, 9.5]
})
cci_val = cci(data["high"], data["low"], data["close"])
print(f"CCI values: {cci_val.tolist()}")
print()

# Test ATR with high = low
print("Testing ATR...")
atr_data = pd.DataFrame({
    "high": [10, 10, 10],
    "low": [10, 10, 10],
    "close": [10, 10, 10]
})
atr_val = atr(atr_data["high"], atr_data["low"], atr_data["close"])
print(f"ATR values: {atr_val.tolist()}")
print()

print("All tests completed successfully!")