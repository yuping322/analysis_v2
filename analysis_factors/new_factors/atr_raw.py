"""
ATR 原始值因子 — 匹配商业数据源 ATR6_raw, ATR14_raw 系列

与现有 atr_14 (ATR/close 归一化) 不同，ATR_raw 是绝对价格波幅。
"""
import numpy as np
import pandas as pd


def compute_atr_raw(daily: pd.DataFrame, window: int) -> pd.Series:
    """
    计算 ATR 原始值 (绝对价格波幅)
    
    ATR = EMA(TR, N) where
    TR = max(H-L, |H-prevC|, |L-prevC|)
    
    Args:
        daily: DataFrame with [date, symbol, open, high, low, close]
        window: ATR 窗口 (6 或 14)
        
    Returns:
        Series: 原始 ATR 值 (绝对价格)
    """
    def _atr_raw(group):
        high = group["high"]
        low = group["low"]
        close = group["close"]
        
        prev_close = close.shift(1)
        tr = pd.concat([
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        
        return tr.ewm(span=window, adjust=False, min_periods=window).mean()
    
    return daily.groupby("symbol", group_keys=False).apply(_atr_raw)


# --- 单因子函数 ---

def compute_ATR6_raw(high, low, close) -> pd.Series:
    """EMA(TR, 6) — 原始值"""
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(span=6, adjust=False, min_periods=6).mean()


def compute_ATR14_raw(high, low, close) -> pd.Series:
    """EMA(TR, 14) — 原始值"""
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(span=14, adjust=False, min_periods=14).mean()
