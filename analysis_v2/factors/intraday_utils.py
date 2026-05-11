"""日内因子共享工具函数"""

from __future__ import annotations

import pandas as pd

NUMERIC_COLS = {"open", "high", "low", "close", "volume", "amount", "prev_close"}


def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """将分时数据中的数字列从字符串转换为 float"""
    if df.empty:
        return df
    for col in df.columns:
        if col in NUMERIC_COLS:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].astype(float)
    return df
