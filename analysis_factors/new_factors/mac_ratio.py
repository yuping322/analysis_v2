"""
MA/close 比值因子 — 匹配商业数据源 MAC5~MAC120 系列
"""
import numpy as np
import pandas as pd


def compute_mac_ratio(daily: pd.DataFrame, window: int) -> pd.Series:
    """
    计算 MA/close 比值

    Args:
        daily: DataFrame with columns [date, symbol, close]
        window: MA 窗口

    Returns:
        Series: SMA(close, window) / close
    """
    ma_val = daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(window, min_periods=window).mean()
    )
    return ma_val / daily["close"]


# --- 单因子计算函数 (for FactorRegistry.register) ---

def compute_MAC5(close: pd.Series) -> pd.Series:
    """SMA(close, 5) / close"""
    ma = close.rolling(5, min_periods=5).mean()
    return ma / close

def compute_MAC10(close: pd.Series) -> pd.Series:
    """SMA(close, 10) / close"""
    ma = close.rolling(10, min_periods=10).mean()
    return ma / close

def compute_MAC20(close: pd.Series) -> pd.Series:
    """SMA(close, 20) / close"""
    ma = close.rolling(20, min_periods=20).mean()
    return ma / close

def compute_MAC60(close: pd.Series) -> pd.Series:
    """SMA(close, 60) / close"""
    ma = close.rolling(60, min_periods=60).mean()
    return ma / close

def compute_MAC120(close: pd.Series) -> pd.Series:
    """SMA(close, 120) / close"""
    ma = close.rolling(120, min_periods=120).mean()
    return ma / close
