"""批量计算函数 - 多symbol DataFrame批量计算指标

设计原则:
1. 输入 DataFrame: [date, symbol, open, high, low, close, volume, ...]
2. 输出 DataFrame: [date, symbol, factor1, factor2, ...]
3. 内部按 symbol 分组，使用 indicators/indicators.py 的纯函数
4. 不负责数据获取和存储
"""
import concurrent.futures
from typing import Optional

import numpy as np
import pandas as pd

from ..indicators.indicators import (
    adx,
    atr,
    bias,
    boll,
    cci,
    ema,
    highest,
    kdj,
    lowest,
    ma,
    macd,
    obv,
    roc,
    rsi,
    vwma,
)
from ..indicators.indicators import momentum as momentum_func
from ..indicators.indicators import volatility as vol_func


def _apply_per_symbol(grouped, func, parallel=True, max_workers=None):
    """对每个 symbol 分组应用函数，返回对齐原始索引的 DataFrame。

    使用 pd.concat 而非 grouped.apply，避免单 symbol 时 pandas 返回 DataFrame 而非 Series 的问题。
    支持并行处理以提升性能。
    """
    # Handle empty input
    if hasattr(grouped, "obj") and grouped.obj.empty:
        obj = grouped.obj
        # Return empty DataFrame/Series with same structure
        sample = func(obj.iloc[:0]) if len(obj) == 0 else func(obj.iloc[:1])
        if isinstance(sample, pd.DataFrame):
            return pd.DataFrame(columns=sample.columns)
        else:
            return pd.Series(dtype=float)

    groups = list(grouped)
    if not parallel or len(groups) == 1:
        # Sequential processing
        parts = []
        for name, group in groups:
            result = func(group)
            result.index = group.index
            parts.append(result)
        return pd.concat(parts).reindex(grouped.obj.index)
    else:
        # Parallel processing via threads (nested functions + ThreadPoolExecutor
        # avoid the PicklingError that ProcessPoolExecutor would cause;
        # pandas/numpy C extensions release the GIL during compute)
        def process_group(name_group):
            name, group = name_group
            result = func(group)
            result.index = group.index
            return result

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            parts = list(executor.map(process_group, groups))

        return pd.concat(parts).reindex(grouped.obj.index)

def compute_ma(df: pd.DataFrame, window: int = None, price_col: str = "close", windows: list = None) -> pd.DataFrame:
    """计算移动平均，支持单个窗口或多个窗口"""
    result = df[["date", "symbol"]].copy()
    
    if df.empty:
        if windows:
            for w in windows:
                result[f"ma_{w}"] = pd.Series(dtype=float)
        elif window:
            result[f"ma_{window}"] = pd.Series(dtype=float)
        return result
    
    # 确定要计算的窗口列表
    if windows is None:
        windows = [window] if window else [5, 10, 20, 60]
    
    for w in windows:
        result[f"ma_{w}"] = df.groupby("symbol")[price_col].transform(
            lambda x: ma(x, w)
        )
    return result


def compute_ema(df: pd.DataFrame, span: int, price_col: str = "close") -> pd.DataFrame:
    """计算指数移动平均"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"ema_{span}"] = pd.Series(dtype=float)
        return result
    result[f"ema_{span}"] = df.groupby("symbol")[price_col].transform(
        lambda x: ema(x, span)
    )
    return result


def compute_rsi(
    df: pd.DataFrame, window: int = None, price_col: str = "close", windows: list = None
) -> pd.DataFrame:
    """计算RSI，支持单个窗口或多个窗口"""
    result = df[["date", "symbol"]].copy()
    
    if df.empty:
        if windows:
            for w in windows:
                result[f"rsi_{w}"] = pd.Series(dtype=float)
        elif window:
            result[f"rsi_{window}"] = pd.Series(dtype=float)
        return result
    
    # 确定要计算的窗口列表
    if windows is None:
        windows = [window] if window else [14]
    
    for w in windows:
        result[f"rsi_{w}"] = df.groupby("symbol")[price_col].transform(
            lambda x: rsi(x, w)
        ).fillna(100.0)
    return result


def compute_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    price_col: str = "close",
) -> pd.DataFrame:
    """计算MACD"""
    for col in ["high", "low", price_col]:
        if col not in df.columns:
            raise KeyError(
                f"compute_macd requires '{col}' column, but got columns: {list(df.columns)}"
            )
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["macd_dif"] = pd.Series(dtype=float)
        result["macd_dea"] = pd.Series(dtype=float)
        result["macd_hist"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _macd_group(g):
        dif, dea, macd_vals = macd(g[price_col], fast, slow, signal)
        return pd.DataFrame({"macd_dif": dif, "macd_dea": dea, "macd_hist": macd_vals})

    macd_df = _apply_per_symbol(grouped, _macd_group)
    result["macd_dif"] = macd_df["macd_dif"].reindex(result.index)
    result["macd_dea"] = macd_df["macd_dea"].reindex(result.index)
    result["macd_hist"] = macd_df["macd_hist"].reindex(result.index)
    return result


def compute_volatility(
    df: pd.DataFrame, window: int = 20, price_col: str = "close", annualize: bool = True
) -> pd.DataFrame:
    """计算历史波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"volatility_{window}"] = pd.Series(dtype=float)
        return result
    result[f"volatility_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: vol_func(x, window, annualize)
    )
    return result


def compute_momentum(
    df: pd.DataFrame, window: int = 10, price_col: str = "close"
) -> pd.DataFrame:
    """计算动量"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"momentum_{window}"] = pd.Series(dtype=float)
        return result
    result[f"momentum_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: momentum_func(x, window)
    )
    return result


def compute_roc(
    df: pd.DataFrame, window: int = 12, price_col: str = "close"
) -> pd.DataFrame:
    """计算变动率"""
    required_cols = ["date", "symbol", price_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"compute_roc 缺少必需的列: {', '.join(missing_cols)}")
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"roc_{window}"] = pd.Series(dtype=float)
        return result
    result[f"roc_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: roc(x, window)
    )
    return result


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算平均真实波幅"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"atr_{window}"] = pd.Series(dtype=float)
        return result
        
    # 检查必需的列是否存在
    required_cols = ["high", "low", "close"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"compute_atr 缺少必需的列: {', '.join(missing_cols)}")
        
    grouped = df.groupby("symbol")

    def _atr_group(g):
        return atr(g["high"], g["low"], g["close"], window)

    result[f"atr_{window}"] = _apply_per_symbol(grouped, _atr_group)
    return result


def compute_boll(
    df: pd.DataFrame, window: int = 20, num_std: float = 2.0, price_col: str = "close"
) -> pd.DataFrame:
    """计算布林带"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["boll_up"] = pd.Series(dtype=float)
        result["boll"] = pd.Series(dtype=float)
        result["boll_down"] = pd.Series(dtype=float)
        result["boll_width"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _boll_group(g):
        upper, mid, lower = boll(g[price_col], window, num_std)
        return pd.DataFrame(
            {
                "boll_up": upper,
                "boll": mid,
                "boll_down": lower,
                "boll_width": upper - lower,
            }
        )

    boll_df = _apply_per_symbol(grouped, _boll_group)
    result["boll_up"] = boll_df["boll_up"].reindex(result.index)
    result["boll"] = boll_df["boll"].reindex(result.index)
    result["boll_down"] = boll_df["boll_down"].reindex(result.index)
    result["boll_width"] = boll_df["boll_width"].reindex(result.index)
    return result


def compute_kdj(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3) -> pd.DataFrame:
    """计算KDJ"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["kdj_k"] = pd.Series(dtype=float)
        result["kdj_d"] = pd.Series(dtype=float)
        result["kdj_j"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _kdj_group(g):
        k, d, j = kdj(g["high"], g["low"], g["close"], n, m1, m2)
        return pd.DataFrame({"kdj_k": k, "kdj_d": d, "kdj_j": j})

    kdj_df = _apply_per_symbol(grouped, _kdj_group)
    result["kdj_k"] = kdj_df["kdj_k"].reindex(result.index)
    result["kdj_d"] = kdj_df["kdj_d"].reindex(result.index)
    result["kdj_j"] = kdj_df["kdj_j"].reindex(result.index)
    return result


def compute_cci(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算CCI"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"cci_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _cci_group(g):
        return cci(g["high"], g["low"], g["close"], window)

    result[f"cci_{window}"] = _apply_per_symbol(grouped, _cci_group)
    return result


def compute_obv(df: pd.DataFrame) -> pd.DataFrame:
    """计算能量潮"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["obv"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _obv_group(g):
        return obv(g["close"], g["volume"])

    result["obv"] = _apply_per_symbol(grouped, _obv_group)
    return result


def compute_vol_ratio(
    df: pd.DataFrame, short_window: int = 5, long_window: int = 20
) -> pd.DataFrame:
    """计算成交量比率

    Note:
        volume 和 amount 的关系：
        - 新浪API: volume=成交量(股), amount=成交额(元)
        - 腾讯API: 无volume，通过 amount/close 推算
        - 两种API的 volume 值在量级上是等价的（都是股数）
    """
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"vol_ratio_{short_window}_{long_window}"] = pd.Series(dtype=float)
        return result

    if "volume" not in df.columns:
        raise ValueError(
            f"compute_vol_ratio requires 'volume' column (unit: shares), "
            f"but got columns: {list(df.columns)}. "
            f"'amount' (unit: currency) is not a valid substitute due to different dimensions."
        )

    grouped = df.groupby("symbol")["volume"]
    vol_short = grouped.transform(lambda x: x.rolling(short_window).mean())
    vol_long = grouped.transform(lambda x: x.rolling(long_window).mean())

    result[f"vol_ratio_{short_window}_{long_window}"] = vol_short / vol_long
    return result


def compute_adx(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算ADX"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"adx_{window}"] = pd.Series(dtype=float)
        result[f"plus_di_{window}"] = pd.Series(dtype=float)
        result[f"minus_di_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _adx_group(g):
        adx_val, plus_di_val, minus_di_val = adx(
            g["high"], g["low"], g["close"], window
        )
        return pd.DataFrame(
            {
                f"adx_{window}": adx_val,
                f"plus_di_{window}": plus_di_val,
                f"minus_di_{window}": minus_di_val,
            }
        )

    adx_df = _apply_per_symbol(grouped, _adx_group)
    result[f"adx_{window}"] = adx_df[f"adx_{window}"].reindex(result.index)
    result[f"plus_di_{window}"] = adx_df[f"plus_di_{window}"].reindex(result.index)
    result[f"minus_di_{window}"] = adx_df[f"minus_di_{window}"].reindex(result.index)
    return result


def compute_bias(
    df: pd.DataFrame, window: int = 10, price_col: str = "close"
) -> pd.DataFrame:
    """计算乖离率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"bias_{window}"] = pd.Series(dtype=float)
        return result
    result[f"bias_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: bias(x, window)
    )
    return result


def compute_vwap(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """计算VWAP"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"vwap_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _vwap_group(g):
        return vwma(g["close"], g["volume"], window)

    result[f"vwap_{window}"] = _apply_per_symbol(grouped, _vwap_group)
    return result


def compute_hhv(
    df: pd.DataFrame, window: int = 20, price_col: str = "close"
) -> pd.DataFrame:
    """计算最高价"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"hhv_{window}"] = pd.Series(dtype=float)
        return result
    result[f"hhv_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: highest(x, window)
    )
    return result


def compute_llv(
    df: pd.DataFrame, window: int = 20, price_col: str = "close"
) -> pd.DataFrame:
    """计算最低价"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"llv_{window}"] = pd.Series(dtype=float)
        return result
    result[f"llv_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: lowest(x, window)
    )
    return result


def compute_all_technical(
    df: pd.DataFrame, target_date: Optional[pd.Timestamp] = None, **kwargs
) -> pd.DataFrame:
    """计算所有技术指标（批量）
    
    Args:
        df: 原始行情数据 [date, symbol, open, high, low, close, volume]
        target_date: 目标日期，如果为None则取最新日期
        **kwargs: 兼容历史参数
    
    Returns:
        包含所有技术指标的 DataFrame
    """
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # 检测 date 列是否是整数索引
    date_is_int = df["date"].dtype in [np.int64, np.int32, np.int_]
    if date_is_int:
        # 整数日期不需要转换，保持原样用于滚动计算
        if target_date is None:
            target_idx = df["date"].max()
        else:
            # target_date 是 Timestamp，需要找到对应的整数索引
            # 由于整数日期不代表真实日期，我们直接用最大值
            target_idx = df["date"].max()
    else:
        df["date"] = pd.to_datetime(df["date"])
        if target_date is None:
            target_idx = None
        else:
            target_idx = None

    # 初始化合并结果，避免冗余中间 DataFrame
    merged = df[["date", "symbol"]].copy()

    # 创建分组对象供后续使用
    grouped = df.groupby("symbol")

    # MA
    for w in [5, 10, 20, 60]:
        merged[f"ma_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: ma(x, w)
        )

    # EMA
    for w in [5, 10, 20]:
        merged[f"ema_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: ema(x, w)
        )

    # RSI
    merged[f"rsi_14"] = df.groupby("symbol")["close"].transform(
        lambda x: rsi(x, 14)
    )

    # MACD — 直接解包结果，避免中间 DataFrame
    def _macd_group(g):
        dif, dea, macd_vals = macd(g["close"])
        return pd.DataFrame({"macd_dif": dif, "macd_dea": dea, "macd_hist": macd_vals})
    macd_cols = _apply_per_symbol(grouped, _macd_group)
    for _col in ["macd_dif", "macd_dea", "macd_hist"]:
        merged[_col] = macd_cols[_col]

    # Volatility
    for w in [20, 60]:
        merged[f"volatility_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: vol_func(x, w)
        )

    # Momentum
    for w in [5, 10, 20, 60]:
        merged[f"momentum_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: momentum_func(x, w)
        )

    # Vol ratio
    grouped_vol = df.groupby("symbol")["volume"]
    vol_short = grouped_vol.transform(lambda x: x.rolling(5).mean())
    vol_long = grouped_vol.transform(lambda x: x.rolling(20).mean())
    merged["vol_ratio_5_20"] = vol_short / vol_long

    # Bollinger
    def _boll_group(g):
        upper, mid, lower = boll(g["close"], 20, 2.0)
        return pd.DataFrame(
            {
                "boll_up": upper,
                "boll": mid,
                "boll_down": lower,
                "boll_width": upper - lower,
            }
        )
    boll_df = _apply_per_symbol(grouped, _boll_group)
    merged["boll_up"] = boll_df["boll_up"]
    merged["boll"] = boll_df["boll"]
    merged["boll_down"] = boll_df["boll_down"]
    merged["boll_width"] = boll_df["boll_width"]

    # ADX
    def _adx_group(g):
        adx_val, plus_di_val, minus_di_val = adx(g["high"], g["low"], g["close"], 14)
        return pd.DataFrame({"adx_14": adx_val, "plus_di_14": plus_di_val, "minus_di_14": minus_di_val})
    adx_df = _apply_per_symbol(grouped, _adx_group)
    merged["adx_14"] = adx_df["adx_14"]
    merged["plus_di_14"] = adx_df["plus_di_14"]
    merged["minus_di_14"] = adx_df["minus_di_14"]

    # CCI
    def _cci_group(g):
        return cci(g["high"], g["low"], g["close"], 14)
    merged["cci_14"] = _apply_per_symbol(grouped, _cci_group)

    # OBV
    def _obv_group(g):
        return obv(g["close"], g["volume"])
    merged["obv"] = _apply_per_symbol(grouped, _obv_group)

    # Bias
    for w in [5, 10, 20]:
        merged[f"bias_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: bias(x, w)
        )

    # HHV / LLV
    for w in [20, 60]:
        merged[f"hhv_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: highest(x, w)
        )
        merged[f"llv_{w}"] = df.groupby("symbol")["close"].transform(
            lambda x: lowest(x, w)
        )

    # 过滤到目标日期：使用每个 symbol 自己的最新日期，避免不同 row counts 时丢失数据
    if date_is_int:
        merged = merged.sort_values(["symbol", "date"]).groupby("symbol").tail(1)
    else:
        if target_date is not None:
            merged = merged[merged["date"] == pd.Timestamp(target_date)]
        else:
            merged = merged.sort_values(["symbol", "date"]).groupby("symbol").tail(1)

    return merged
