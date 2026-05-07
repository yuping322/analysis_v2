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
    atr_norm as atr_norm_func,
    bias,
    body_ratio,
    boll,
    breakout_strength,
    cci,
    close_location_value,
    close_open_ratio,
    cmf as cmf_func,
    cmf_20,
    distance_to_high,
    distance_to_low,
    downside_risk as downside_risk_func,
    efficiency_ratio as efficiency_ratio_func,
    ema,
    ema_cross,
    force_index,
    garman_klass_vol,
    garman_klass_volatility,
    high_low_ratio,
    highest,
    kama as kama_func,
    kdj,
    kurtosis,
    log_return,
    lower_shadow_ratio,
    lowest,
    ma,
    ma_multi_align,
    macd,
    macd_cross,
    max_drawdown,
    momentum_acceleration,
    obv,
    parkinson_vol,
    parkinson_volatility,
    percentile_rank,
    price_change,
    price_momentum_strength,
    reversal,
    roc,
    rogers_satchell_volatility,
    rsi,
    skewness,
    sortino_ratio as sortino_ratio_func,
    upper_shadow_ratio,
    var_95 as var_95_func,
    variance,
    volatility as vol_func,
    volume_ma_ratio,
    volume_zscore,
    vwma,
)
from ..indicators.indicators import momentum as momentum_func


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
    df: pd.DataFrame, window: int = 20, price_col: str = "close",
    annualize: bool = True, clip: float | None = None
) -> pd.DataFrame:
    """计算历史波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"volatility_{window}"] = pd.Series(dtype=float)
        return result
    result[f"volatility_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: vol_func(x, window, annualize, clip)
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


def compute_parkinson_volatility(
    df: pd.DataFrame, window: int = 20, annualize: bool = True
) -> pd.DataFrame:
    """计算Parkinson波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"parkinson_vol_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        return parkinson_volatility(g["high"], g["low"], window, annualize)

    result[f"parkinson_vol_{window}"] = _apply_per_symbol(grouped, _group)
    return result


def compute_garman_klass_volatility(
    df: pd.DataFrame, window: int = 20, annualize: bool = True
) -> pd.DataFrame:
    """计算Garman-Klass波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"garman_klass_vol_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        return garman_klass_volatility(
            g["open"], g["high"], g["low"], g["close"], window, annualize
        )

    result[f"garman_klass_vol_{window}"] = _apply_per_symbol(grouped, _group)
    return result


def compute_rogers_satchell_volatility(
    df: pd.DataFrame, window: int = 20, annualize: bool = True
) -> pd.DataFrame:
    """计算Rogers-Satchell波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["rogers_satchell_vol"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        return rogers_satchell_volatility(
            g["open"], g["high"], g["low"], g["close"], window, annualize
        )

    result["rogers_satchell_vol"] = _apply_per_symbol(grouped, _group)
    return result


def compute_downside_risk(
    df: pd.DataFrame, window: int = 20, annualize: bool = True
) -> pd.DataFrame:
    """计算下行风险"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["downside_risk"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")["close"]
    result["downside_risk"] = grouped.transform(
        lambda x: downside_risk_func(x, window, annualize)
    )
    return result


def compute_var_95(
    df: pd.DataFrame, window: int = 20
) -> pd.DataFrame:
    """计算95% VaR"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"var_95_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")["close"]
    result[f"var_95_{window}"] = grouped.transform(
        lambda x: var_95_func(x, window)
    )
    return result


def compute_efficiency_ratio(
    df: pd.DataFrame, window: int = 20
) -> pd.DataFrame:
    """计算趋势效率比率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"efficiency_ratio_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")["close"]
    result[f"efficiency_ratio_{window}"] = grouped.transform(
        lambda x: efficiency_ratio_func(x, window)
    )
    return result


def compute_kama(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """计算KAMA（Kaufman自适应移动平均）"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"kama_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")["close"]
    result[f"kama_{window}"] = grouped.transform(
        lambda x: kama_func(x, window)
    )
    return result


def compute_kama_ratio(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """计算KAMA偏离度 (close/kama - 1)"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"kama_ratio_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")
    kama_val = grouped["close"].transform(lambda x: kama_func(x, window))
    result[f"kama_ratio_{window}"] = df["close"] / kama_val - 1
    return result


def compute_ma_multi_align(df: pd.DataFrame) -> pd.DataFrame:
    """计算均线多头排列强度"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["ma_multi_align"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")["close"]
    ma5 = grouped.transform(lambda x: ma(x, 5))
    ma10 = grouped.transform(lambda x: ma(x, 10))
    ma20 = grouped.transform(lambda x: ma(x, 20))
    ma60 = grouped.transform(lambda x: ma(x, 60))
    score = ((ma5 > ma10).astype(float) + (ma10 > ma20).astype(float) + (ma20 > ma60).astype(float)) / 3.0
    result["ma_multi_align"] = score
    return result


def compute_cmf(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """计算Chaikin Money Flow"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"cmf_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        return cmf_func(g["high"], g["low"], g["close"], g["volume"], window)

    result[f"cmf_{window}"] = _apply_per_symbol(grouped, _group)
    return result


def compute_force_index(df: pd.DataFrame) -> pd.DataFrame:
    """计算强力指数"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["force_index"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        return (g["close"] - g["close"].shift(1)) * g["volume"]

    result["force_index"] = _apply_per_symbol(grouped, _group)
    return result


def compute_force_index_ma(df: pd.DataFrame) -> pd.DataFrame:
    """计算强力指数均线（13日EMA）"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["force_index_ma"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        fi = (g["close"] - g["close"].shift(1)) * g["volume"]
        return fi.ewm(span=13, adjust=False).mean()

    result["force_index_ma"] = _apply_per_symbol(grouped, _group)
    return result


def compute_obv_slope(df: pd.DataFrame) -> pd.DataFrame:
    """计算OBV斜率（5日变化量）"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["obv_slope"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        obv_val = obv(g["close"], g["volume"])
        return obv_val - obv_val.shift(5)

    result["obv_slope"] = _apply_per_symbol(grouped, _group)
    return result


def compute_sortino_ratio(
    df: pd.DataFrame, window: int = 20, annualize: bool = True
) -> pd.DataFrame:
    """计算滚动Sortino比率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"sortino_ratio_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")["close"]
    result[f"sortino_ratio_{window}"] = grouped.transform(
        lambda x: sortino_ratio_func(x, window, annualize)
    )
    return result


def compute_atr_norm(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算ATR标准化"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["atr_norm"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")

    def _group(g):
        return atr_norm_func(g["high"], g["low"], g["close"], window)

    result["atr_norm"] = _apply_per_symbol(grouped, _group)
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


def compute_body_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """K线实体占比"""
    from ..indicators.indicators import body_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["body_ratio"] = pd.Series(dtype=float)
        return result
    result["body_ratio"] = body_ratio(df["open"], df["close"], df["high"], df["low"])
    return result

def compute_upper_shadow_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """上影线占比"""
    from ..indicators.indicators import upper_shadow_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["upper_shadow_ratio"] = pd.Series(dtype=float)
        return result
    result["upper_shadow_ratio"] = upper_shadow_ratio(df["high"], df["open"], df["close"], df["low"])
    return result

def compute_lower_shadow_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """下影线占比"""
    from ..indicators.indicators import lower_shadow_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["lower_shadow_ratio"] = pd.Series(dtype=float)
        return result
    result["lower_shadow_ratio"] = lower_shadow_ratio(df["low"], df["open"], df["close"], df["high"])
    return result

def compute_close_location(df: pd.DataFrame) -> pd.DataFrame:
    """收盘价位置"""
    from ..indicators.indicators import close_location_value
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["close_location_value"] = pd.Series(dtype=float)
        return result
    result["close_location_value"] = close_location_value(df["high"], df["low"], df["close"])
    return result

def compute_high_low_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """高低价比"""
    from ..indicators.indicators import high_low_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["high_low_ratio"] = pd.Series(dtype=float)
        return result
    result["high_low_ratio"] = high_low_ratio(df["high"], df["low"])
    return result

def compute_close_open_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """收开比"""
    from ..indicators.indicators import close_open_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["close_open_ratio"] = pd.Series(dtype=float)
        return result
    result["close_open_ratio"] = close_open_ratio(df["close"], df["open"])
    return result

def compute_percentile_rank(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """价格百分位"""
    from ..indicators.indicators import percentile_rank
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"percentile_{window}"] = pd.Series(dtype=float)
        return result
    result[f"percentile_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: percentile_rank(x, window)
    )
    return result

def compute_distance_to_high(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """距高点距离"""
    from ..indicators.indicators import distance_to_high
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"distance_to_high_{window}"] = pd.Series(dtype=float)
        return result
    result[f"distance_to_high_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: distance_to_high(x, window)
    )
    return result

def compute_distance_to_low(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """距低点距离"""
    from ..indicators.indicators import distance_to_low
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"distance_to_low_{window}"] = pd.Series(dtype=float)
        return result
    result[f"distance_to_low_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: distance_to_low(x, window)
    )
    return result

def compute_breakout_strength(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """突破强度"""
    from ..indicators.indicators import breakout_strength
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"breakout_strength_{window}"] = pd.Series(dtype=float)
        return result
    result[f"breakout_strength_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: breakout_strength(x, window)
    )
    return result

def compute_max_drawdown(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """最大回撤"""
    from ..indicators.indicators import max_drawdown
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"max_drawdown_{window}"] = pd.Series(dtype=float)
        return result
    result[f"max_drawdown_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: max_drawdown(x, window)
    )
    return result


def compute_parkinson_vol(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Parkinson波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"parkinson_vol_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")
    result[f"parkinson_vol_{window}"] = grouped.apply(
        lambda g: pd.Series(parkinson_vol(g["high"], g["low"], window).values, index=g.index)
    ).reset_index(level=0, drop=True)
    return result


def compute_garman_klass_vol(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Garman-Klass波动率"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"garman_klass_vol_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")
    result[f"garman_klass_vol_{window}"] = grouped.apply(
        lambda g: pd.Series(garman_klass_vol(g["open"], g["high"], g["low"], g["close"], window).values, index=g.index)
    ).reset_index(level=0, drop=True)
    return result


def compute_downside_risk(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """下行风险"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["downside_risk"] = pd.Series(dtype=float)
        return result
    result["downside_risk"] = df.groupby("symbol")[price_col].transform(
        lambda x: downside_risk(x, window)
    )
    return result


def compute_var_95(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """95% VaR"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"var_95_{window}"] = pd.Series(dtype=float)
        return result
    result[f"var_95_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: var_95(x, window)
    )
    return result


def compute_variance(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """方差"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"variance_{window}"] = pd.Series(dtype=float)
        return result
    result[f"variance_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: variance(x, window)
    )
    return result


def compute_skewness(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """偏度"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"skewness_{window}"] = pd.Series(dtype=float)
        return result
    result[f"skewness_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: skewness(x, window)
    )
    return result


def compute_kurtosis(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """峰度"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"kurtosis_{window}"] = pd.Series(dtype=float)
        return result
    result[f"kurtosis_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: kurtosis(x, window)
    )
    return result


def compute_efficiency_ratio(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """价格效率比"""
    from ..indicators.indicators import efficiency_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"efficiency_ratio_{window}"] = pd.Series(dtype=float)
        return result
    result[f"efficiency_ratio_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: efficiency_ratio(x, window)
    )
    return result


def compute_ma_multi_align(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """均线多头排列"""
    from ..indicators.indicators import ma_multi_align
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["ma_multi_align"] = pd.Series(dtype=float)
        return result
    result["ma_multi_align"] = df.groupby("symbol")[price_col].transform(
        lambda x: ma_multi_align(x)
    )
    return result


def compute_force_index(df: pd.DataFrame, price_col: str = "close", vol_col: str = "volume") -> pd.DataFrame:
    """力量指数"""
    from ..indicators.indicators import force_index
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["force_index"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")
    result["force_index"] = grouped.apply(
        lambda g: pd.Series(force_index(g[price_col], g[vol_col]).values, index=g.index)
    ).reset_index(level=0, drop=True)
    return result


def compute_force_index_ma(df: pd.DataFrame, ma_window: int = 13) -> pd.DataFrame:
    """力量指数均线"""
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["force_index_ma"] = pd.Series(dtype=float)
        return result
    from ..indicators.indicators import force_index, ma
    grouped = df.groupby("symbol")
    def _fi_ma(g):
        fi = force_index(g["close"], g["volume"])
        return pd.Series(ma(fi, ma_window).values, index=g.index)
    result["force_index_ma"] = grouped.apply(_fi_ma).reset_index(level=0, drop=True)
    return result


def compute_cmf(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Chaikin Money Flow"""
    from ..indicators.indicators import cmf_20
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"cmf_{window}"] = pd.Series(dtype=float)
        return result
    grouped = df.groupby("symbol")
    result[f"cmf_{window}"] = grouped.apply(
        lambda g: pd.Series(cmf_20(g["high"], g["low"], g["close"], g["volume"]).values, index=g.index)
    ).reset_index(level=0, drop=True)
    return result


def compute_volume_zscore(df: pd.DataFrame, window: int = 20, vol_col: str = "volume") -> pd.DataFrame:
    """成交量Z-Score"""
    from ..indicators.indicators import volume_zscore
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"volume_zscore_{window}"] = pd.Series(dtype=float)
        return result
    result[f"volume_zscore_{window}"] = df.groupby("symbol")[vol_col].transform(
        lambda x: volume_zscore(x, window)
    )
    return result


def compute_volume_ma_ratio(df: pd.DataFrame, window: int = 20, vol_col: str = "volume") -> pd.DataFrame:
    """量比(volume/MA)"""
    from ..indicators.indicators import volume_ma_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["volume_ma_ratio"] = pd.Series(dtype=float)
        return result
    result["volume_ma_ratio"] = df.groupby("symbol")[vol_col].transform(
        lambda x: volume_ma_ratio(x, window)
    )
    return result


def compute_log_return(df: pd.DataFrame, window: int = 1, price_col: str = "close") -> pd.DataFrame:
    """对数收益率"""
    from ..indicators.indicators import log_return
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"log_return_{window}"] = pd.Series(dtype=float)
        return result
    result[f"log_return_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: log_return(x, window)
    )
    return result


def compute_price_change(df: pd.DataFrame, window: int = 1, price_col: str = "close") -> pd.DataFrame:
    """价格变化"""
    from ..indicators.indicators import price_change
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"price_change_{window}"] = pd.Series(dtype=float)
        return result
    result[f"price_change_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: price_change(x, window)
    )
    return result


def compute_reversal(df: pd.DataFrame, window: int = 10, price_col: str = "close") -> pd.DataFrame:
    """反转因子"""
    from ..indicators.indicators import reversal
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"reversal_{window}"] = pd.Series(dtype=float)
        return result
    result[f"reversal_{window}"] = df.groupby("symbol")[price_col].transform(
        lambda x: reversal(x, window)
    )
    return result


def compute_momentum_acceleration(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """动量加速度"""
    from ..indicators.indicators import momentum_acceleration
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["momentum_acceleration"] = pd.Series(dtype=float)
        return result
    result["momentum_acceleration"] = df.groupby("symbol")[price_col].transform(
        lambda x: momentum_acceleration(x)
    )
    return result


def compute_price_momentum_strength(df: pd.DataFrame, window: int = 20, price_col: str = "close") -> pd.DataFrame:
    """动量强度"""
    from ..indicators.indicators import price_momentum_strength
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["price_momentum_strength"] = pd.Series(dtype=float)
        return result
    result["price_momentum_strength"] = df.groupby("symbol")[price_col].transform(
        lambda x: price_momentum_strength(x, window)
    )
    return result


def compute_ema_cross(df: pd.DataFrame, fast: int = 12, slow: int = 26, price_col: str = "close") -> pd.DataFrame:
    """EMA交叉比"""
    from ..indicators.indicators import ema_cross
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"emac_{fast}"] = pd.Series(dtype=float)
        return result
    result[f"emac_{fast}"] = df.groupby("symbol")[price_col].transform(
        lambda x: ema_cross(x, fast, slow)
    )
    return result


def compute_macd_cross(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """MACD交叉比"""
    from ..indicators.indicators import macd_cross
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["macdc"] = pd.Series(dtype=float)
        return result
    result["macdc"] = df.groupby("symbol")[price_col].transform(
        lambda x: macd_cross(x)
    )
    return result


# ===== Volatility Group =====
def compute_parkinson_vol(df, window=20):
    from ..indicators.indicators import parkinson_vol
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"parkinson_vol_{window}"] = pd.Series(dtype=float)
        return result
    def _func(g):
        return parkinson_vol(g["high"], g["low"], window)
    result[f"parkinson_vol_{window}"] = df.groupby("symbol").apply(_func).reset_index(level=0, drop=True)
    return result

def compute_garman_klass_vol(df, window=20):
    from ..indicators.indicators import garman_klass_vol
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"garman_klass_vol_{window}"] = pd.Series(dtype=float)
        return result
    def _func(g):
        return garman_klass_vol(g["open"], g["high"], g["low"], g["close"], window)
    result[f"garman_klass_vol_{window}"] = df.groupby("symbol").apply(_func).reset_index(level=0, drop=True)
    return result

def compute_downside_risk(df, window=20):
    from ..indicators.indicators import downside_risk
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"downside_risk"] = pd.Series(dtype=float)
        return result
    result["downside_risk"] = df.groupby("symbol")["close"].transform(lambda x: downside_risk(x, window))
    return result

def compute_var_95(df, window=20):
    from ..indicators.indicators import var_95
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"var_95_{window}"] = pd.Series(dtype=float)
        return result
    result[f"var_95_{window}"] = df.groupby("symbol")["close"].transform(lambda x: var_95(x, window))
    return result

def compute_variance(df, window=20, annualize=True):
    from ..indicators.indicators import variance
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"variance_{window}"] = pd.Series(dtype=float)
        return result
    result[f"variance_{window}"] = df.groupby("symbol")["close"].transform(lambda x: variance(x, window, annualize))
    return result

def compute_skewness(df, window=20):
    from ..indicators.indicators import skewness
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"skewness_{window}"] = pd.Series(dtype=float)
        return result
    result[f"skewness_{window}"] = df.groupby("symbol")["close"].transform(lambda x: skewness(x, window))
    return result

def compute_kurtosis(df, window=20):
    from ..indicators.indicators import kurtosis
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"kurtosis_{window}"] = pd.Series(dtype=float)
        return result
    result[f"kurtosis_{window}"] = df.groupby("symbol")["close"].transform(lambda x: kurtosis(x, window))
    return result

def compute_volatility_ext(df, window=20, annualize=True):
    """Extended volatility (wrapper for non-standard windows like 120, 250)"""
    from ..indicators.indicators import volatility
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"volatility_{window}"] = pd.Series(dtype=float)
        return result
    result[f"volatility_{window}"] = df.groupby("symbol")["close"].transform(lambda x: volatility(x, window, annualize))
    return result

# ===== Candlestick Group =====
def compute_candlestick(df):
    from ..indicators.indicators import body_ratio, upper_shadow_ratio, lower_shadow_ratio
    from ..indicators.indicators import close_location_value, high_low_ratio, close_open_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        for col in ["body_ratio","upper_shadow_ratio","lower_shadow_ratio","close_location_value","high_low_ratio","close_open_ratio"]:
            result[col] = pd.Series(dtype=float)
        return result
    result["body_ratio"] = body_ratio(df["open"], df["close"], df["high"], df["low"])
    result["upper_shadow_ratio"] = upper_shadow_ratio(df["high"], df["open"], df["close"], df["low"])
    result["lower_shadow_ratio"] = lower_shadow_ratio(df["low"], df["open"], df["close"], df["high"])
    result["close_location_value"] = close_location_value(df["high"], df["low"], df["close"])
    result["high_low_ratio"] = high_low_ratio(df["high"], df["low"])
    result["close_open_ratio"] = close_open_ratio(df["close"], df["open"])
    return result

# ===== Price Position Group =====
def compute_percentile(df, window=20):
    from ..indicators.indicators import percentile_rank
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"percentile_{window}"] = pd.Series(dtype=float)
        return result
    result[f"percentile_{window}"] = df.groupby("symbol")["close"].transform(lambda x: percentile_rank(x, window))
    return result

def compute_distance_to_high(df, window=20):
    from ..indicators.indicators import distance_to_high
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"distance_to_high_{window}"] = pd.Series(dtype=float)
        return result
    result[f"distance_to_high_{window}"] = df.groupby("symbol")["close"].transform(lambda x: distance_to_high(x, window))
    return result

def compute_distance_to_low(df, window=20):
    from ..indicators.indicators import distance_to_low
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"distance_to_low_{window}"] = pd.Series(dtype=float)
        return result
    result[f"distance_to_low_{window}"] = df.groupby("symbol")["close"].transform(lambda x: distance_to_low(x, window))
    return result

def compute_breakout_strength(df, window=20):
    from ..indicators.indicators import breakout_strength
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"breakout_strength_{window}"] = pd.Series(dtype=float)
        return result
    result[f"breakout_strength_{window}"] = df.groupby("symbol")["close"].transform(lambda x: breakout_strength(x, window))
    return result

def compute_max_drawdown(df, window=20):
    from ..indicators.indicators import max_drawdown
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"max_drawdown_{window}"] = pd.Series(dtype=float)
        return result
    result[f"max_drawdown_{window}"] = df.groupby("symbol")["close"].transform(lambda x: max_drawdown(x, window))
    return result

# ===== Volume/Money Flow Group =====
def compute_volume_zscore(df, window=20):
    from ..indicators.indicators import volume_zscore
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"volume_zscore_{window}"] = pd.Series(dtype=float)
        return result
    result[f"volume_zscore_{window}"] = df.groupby("symbol")["volume"].transform(lambda x: volume_zscore(x, window))
    return result

def compute_volume_ma_ratio(df, window=20):
    from ..indicators.indicators import volume_ma_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"volume_ma_ratio"] = pd.Series(dtype=float)
        return result
    result["volume_ma_ratio"] = df.groupby("symbol")["volume"].transform(lambda x: volume_ma_ratio(x, window))
    return result

def compute_cmf(df):
    from ..indicators.indicators import cmf_20
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["cmf_20"] = pd.Series(dtype=float)
        return result
    def _func(g):
        return cmf_20(g["high"], g["low"], g["close"], g["volume"])
    result["cmf_20"] = df.groupby("symbol").apply(_func).reset_index(level=0, drop=True)
    return result

def compute_force_index(df):
    from ..indicators.indicators import force_index
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["force_index"] = pd.Series(dtype=float)
        return result
    def _func(g):
        return force_index(g["close"], g["volume"])
    result["force_index"] = df.groupby("symbol").apply(_func).reset_index(level=0, drop=True)
    return result

def compute_atr_norm(df, window=14):
    """ATR归一化: ATR / close"""
    from ..indicators.indicators import atr
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"atr_norm"] = pd.Series(dtype=float)
        return result
    def _func(g):
        return atr(g["high"], g["low"], g["close"], window) / g["close"].replace(0, np.nan)
    result["atr_norm"] = df.groupby("symbol").apply(_func).reset_index(level=0, drop=True)
    return result

# ===== Momentum/Returns Group =====
def compute_log_return(df, window=1):
    from ..indicators.indicators import log_return
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"log_return_{window}"] = pd.Series(dtype=float)
        return result
    result[f"log_return_{window}"] = df.groupby("symbol")["close"].transform(lambda x: log_return(x, window))
    return result

def compute_price_change(df, window=1):
    from ..indicators.indicators import price_change
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"price_change_{window}"] = pd.Series(dtype=float)
        return result
    result[f"price_change_{window}"] = df.groupby("symbol")["close"].transform(lambda x: price_change(x, window))
    return result

def compute_reversal(df, window=10):
    from ..indicators.indicators import reversal
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"reversal_{window}"] = pd.Series(dtype=float)
        return result
    result[f"reversal_{window}"] = df.groupby("symbol")["close"].transform(lambda x: reversal(x, window))
    return result

def compute_momentum_acceleration(df):
    from ..indicators.indicators import momentum_acceleration
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["momentum_acceleration"] = pd.Series(dtype=float)
        return result
    result["momentum_acceleration"] = df.groupby("symbol")["close"].transform(momentum_acceleration)
    return result

def compute_price_momentum_strength(df, window=20):
    from ..indicators.indicators import price_momentum_strength
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"price_momentum_strength"] = pd.Series(dtype=float)
        return result
    result[f"price_momentum_strength"] = df.groupby("symbol")["close"].transform(lambda x: price_momentum_strength(x, window))
    return result

# ===== EMA Cross / MACD Cross =====
def compute_emac(df, fast=12, slow=26):
    from ..indicators.indicators import ema_cross
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"emac_{fast}"] = pd.Series(dtype=float)
        return result
    result[f"emac_{fast}"] = df.groupby("symbol")["close"].transform(lambda x: ema_cross(x, fast, slow))
    return result

def compute_macdc(df):
    from ..indicators.indicators import macd_cross
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["macdc"] = pd.Series(dtype=float)
        return result
    result["macdc"] = df.groupby("symbol")["close"].transform(macd_cross)
    return result

# ===== Efficiency / MA Align =====
def compute_efficiency_ratio(df, window=20):
    from ..indicators.indicators import efficiency_ratio
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result[f"efficiency_ratio_{window}"] = pd.Series(dtype=float)
        return result
    result[f"efficiency_ratio_{window}"] = df.groupby("symbol")["close"].transform(lambda x: efficiency_ratio(x, window))
    return result

def compute_ma_multi_align(df):
    from ..indicators.indicators import ma_multi_align
    result = df[["date", "symbol"]].copy()
    if df.empty:
        result["ma_multi_align"] = pd.Series(dtype=float)
        return result
    result["ma_multi_align"] = df.groupby("symbol")["close"].transform(ma_multi_align)
    return result
