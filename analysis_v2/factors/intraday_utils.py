"""日内因子共享工具函数"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.field_mapping import NUMERIC_COLS
from analysis_v2.core.utils import ensure_numeric as _ensure_numeric


def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """将分时数据中的数字列从字符串转换为 float"""
    numeric_cols = [c for c in df.columns if c in NUMERIC_COLS]
    return _ensure_numeric(df, numeric_cols)
